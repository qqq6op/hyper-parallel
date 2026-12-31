# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Worker: numeric gradient-sync parity for graph DDP/HSDP/FSDP at ``pp=1``.

Distinct per-rank data makes missing gradient reductions observable: DDP ranks
must agree on full parameters, HSDP replicas on each shard, and FSDP shards must
gather to the DDP reference trajectory.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.distributed as dist

from _graph_pp_st_helpers import (
    _assert_consistent_within_group,
    _assert_distinct_inputs,
    _assert_states_close,
    _build_trainer_config,
    _gather_full,
    _local_state,
)
from hyper_parallel.trainer.callbacks import Callback, TrainerState
from hyper_parallel.trainer.text_trainer import TextTrainer

_STEPS = 3
_MODE_SHARD = {"fsdp": 4, "hsdp": 2, "ddp": 1}
_DDP_REFERENCE = "ddp_full.pt"


class _ParityProbe(Callback):
    """Record inputs/losses and run the gradient-sync check while groups live."""

    def __init__(self, trainer, mode: str, parity_dir: str) -> None:
        """Bind the probe to the trainer and the requested DP mode."""
        super().__init__(trainer)
        self.mode = mode
        self.parity_dir = parity_dir
        self.losses: List[float] = []
        self.input_fingerprints: List[float] = []

    def on_micro_step_begin(
        self, state: TrainerState, micro_batch: Dict[str, Any], **kwargs: Any
    ) -> None:
        """Fingerprint each micro-batch so identical per-rank data is caught.

        Args:
            state: Current trainer state.
            micro_batch: Prepared micro-batch inputs for this step.
            **kwargs: Additional hook context.
        """
        del state, kwargs
        input_ids = micro_batch.get("input_ids")
        if isinstance(input_ids, torch.Tensor):
            self.input_fingerprints.append(
                float(input_ids.detach().float().sum().item())
            )

    def on_step_end(
        self, state: TrainerState, loss: float, loss_dict: dict,
        grad_norm: float, **kwargs: Any,
    ) -> None:
        """Record the step loss and reject non-finite values.

        Args:
            state: Current trainer state.
            loss: Scalar loss reported for this step.
            loss_dict: Named loss components for this step.
            grad_norm: Gradient norm reported for this step.
            **kwargs: Additional hook context.
        """
        del loss_dict, kwargs
        if self.mode in ("ddp", "hsdp"):
            path = os.path.join(self.parity_dir, f"{self.mode}_{dist.get_rank()}_{state.global_step}.pt")
            result = (_local_state(self.trainer.model), loss, grad_norm)
            if self.trainer.config.compile.optimizer_in_graph:
                compiler = self.trainer.graph_compiler
                assert compiler.pass_config.dp_mode == self.mode
                assert not compiler.joint_graph.graph_module.meta.get("deferred_replica_gradients")
                reference = torch.load(path, map_location="cpu", weights_only=True)
                torch.testing.assert_close(result, reference, atol=0, rtol=0)
            else:
                torch.save(result, path)
        value = float(loss)
        assert math.isfinite(value), f"non-finite loss: {value}"
        self.losses.append(value)

    def on_train_end(self, state: TrainerState, **kwargs: Any) -> None:
        """Run the mode-specific gradient-sync check while groups are alive.

        Args:
            state: Current trainer state.
            **kwargs: Additional hook context.
        """
        del state, kwargs
        rank = dist.get_rank()
        _assert_distinct_inputs(
            self.input_fingerprints, _STEPS * self.trainer.num_micro_batches
        )
        if self.mode == "ddp":
            cpu_state = _local_state(self.trainer.model)
            _assert_consistent_within_group(cpu_state, None, "ddp world")
            if rank == 0:
                torch.save(
                    cpu_state, os.path.join(self.parity_dir, _DDP_REFERENCE)
                )
            return
        if self.mode == "hsdp":
            replicate_group = self.trainer.mesh.fsdp_non_moe_mesh[
                "fsdp_replicate"
            ].get_group()
            _assert_consistent_within_group(
                _local_state(self.trainer.model),
                replicate_group,
                "hsdp replicate",
            )
            return
        reference_path = os.path.join(self.parity_dir, _DDP_REFERENCE)
        if not os.path.isfile(reference_path):
            raise AssertionError(
                f"missing DDP reference {reference_path}; run the ddp phase first"
            )
        shard_group = self.trainer.mesh.fsdp_non_moe_mesh[
            "fsdp_shard"
        ].get_group()
        full_state = _gather_full(self.trainer.model, shard_group)
        ddp_state = torch.load(reference_path, map_location="cpu")
        _assert_states_close(full_state, ddp_state, f"fsdp rank={rank} full-vs-ddp")


def test_capture_and_compare() -> None:
    """Run one parity mode selected by ``HP_PARITY_MODE`` / ``HP_PARITY_DIR``."""
    phase = os.environ["HP_PARITY_MODE"]
    mode = phase.removeprefix("joint_")
    parity_dir = os.environ["HP_PARITY_DIR"]
    if mode not in _MODE_SHARD:
        raise ValueError(f"unknown parity mode {mode!r}")
    config = _build_trainer_config(dp_shard_size=_MODE_SHARD[mode], steps=_STEPS)
    config.training.enable_full_determinism = True
    config.training.max_grad_norm = 0.1
    config.compile.optimizer_in_graph = phase.startswith("joint_")
    trainer = TextTrainer(config)
    probe = _ParityProbe(trainer.base, mode, parity_dir)
    trainer.base._callbacks.append(probe)  # pylint: disable=protected-access
    trainer.train()
    if trainer.base.state.global_step != _STEPS:
        raise AssertionError(
            f"expected {_STEPS} steps, got {trainer.base.state.global_step}"
        )
    if len(probe.losses) != _STEPS:
        raise AssertionError(
            f"expected {_STEPS} recorded losses, got {probe.losses}"
        )


class _ResumeProbe(Callback):
    """Compare each resumed update with the uninterrupted run on the same rank."""

    def __init__(self, trainer, directory: Path, resume: bool) -> None:
        super().__init__(trainer)
        self.directory = directory
        self.resume = resume
        self.steps = []

    def on_step_end(self, state: TrainerState, loss: float, grad_norm: float, **kwargs: Any) -> None:
        """Check model shards, AdamW moments, counters and scheduled learning rates."""
        self.steps.append(state.global_step)
        if state.global_step == 1:
            return
        path = self.directory / f"reference_{dist.get_rank()}_{state.global_step}.pt"
        result = (_local_state(self.trainer.model), loss, grad_norm)
        groups = []
        for leaf in self.trainer.optimizer.chained_optimizers:
            for group in leaf.param_groups:
                slots = [{k: v.detach().cpu() for k, v in leaf.state[p].items()} for p in group["params"]]
                groups.append((group["step"], group["lr"], group["eps"], slots))
        if self.resume:
            reference = torch.load(path, map_location="cpu", weights_only=True)
            torch.testing.assert_close((result, groups), reference, atol=0, rtol=0)
        else:
            torch.save((result, groups), path)


def test_joint_checkpoint() -> None:
    """Restart HSDP from step one with fresh processes and a different initial AdamW epsilon."""
    directory = Path(os.environ["HP_CHECKPOINT_DIR"])
    checkpoint = directory / "global_step_1"
    resume = checkpoint.is_dir()
    config = _build_trainer_config(dp_shard_size=2, steps=_STEPS)
    config.training.enable_full_determinism = True
    config.training.max_grad_norm = 0.1
    config.compile.optimizer_in_graph = True
    config.lr_scheduler = config.lr_scheduler.replace(lr_decay_style="linear")
    config.checkpoint.checkpoint_dir = str(directory)
    config.checkpoint.save_ckpt = not resume
    config.checkpoint.save_steps = 1
    config.checkpoint.save_epochs = 0
    if resume:
        config.checkpoint.restore_from = str(checkpoint)
    trainer = TextTrainer(config)
    if resume:
        # A constant captured before restoring the parameter groups would invalidate the trace.
        for group in trainer.base.optimizer.param_groups:
            group["eps"] = 0.02
    probe = _ResumeProbe(trainer.base, directory, resume)
    trainer.base._callbacks.append(probe)  # pylint: disable=protected-access
    trainer.train()
    assert checkpoint.is_dir()
    assert probe.steps == ([2, 3] if resume else [1, 2, 3])


if __name__ == "__main__":
    test_capture_and_compare()
