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
"""CPU coverage for tracing isolated optimizer steps and inlining their FX graphs."""

import copy
import unittest
from unittest.mock import patch

import torch
from torch import nn

from hyper_parallel.compile import GraphCompiler, PassConfig
from hyper_parallel.compile.tracer.optimizer_tracer import bind_groups
from hyper_parallel.core.optimizer.adamw import AdamW
from hyper_parallel.core.optimizer.muon import Muon
from hyper_parallel.core.optimizer.optimizer import ChainedOptimizer
from hyper_parallel.core.optimizer.sinkhorn import Sinkhorn
from hyper_parallel.core.utils.clip_grad import clip_grad_norm_


def _chain(model):
    return ChainedOptimizer(model, {
        "sgd": torch.optim.SGD([model.bias], lr=0.125, foreach=False),
        "adamw": AdamW([model.weight], lr=0.01, amsgrad=True),
    })


def _loss(model, x):
    return model(x).square().sum()


class TestOptimizerPass(unittest.TestCase):
    """Exercise the same merger with and without optimizer state."""

    def test_replica_reduction(self) -> None:
        """Standalone joint graphs count tokens on each DP axis and reject delayed updates."""
        for mode, groups in (("ddp", ("replica",)), ("hsdp", ("shard", "replica"))):
            with self.subTest(mode=mode):
                model = nn.Linear(3, 2)
                compiler = GraphCompiler(
                    model, _loss, PassConfig(fsdp_enabled=True, dp_mode=mode, dp_replicate_degree=2),
                    optimizer=_chain(model), device=torch.device("cpu"),
                )
                compiler._fsdp_mesh = object()
                compiler._mesh_group_names.update(fsdp="shard", dp_replicate="replica")
                compiler.set_requires_replica_sync(True)
                self.assertFalse(compiler._should_defer_replica_all_reduce())
                self.assertEqual(compiler._token_reduction_groups(), groups)
                with self.assertRaisesRegex(ValueError, "immediate replica synchronization"):
                    compiler.set_requires_replica_sync(False)

    def test_token_count_contract(self) -> None:
        """Compile once with a count, vary it on replay, and reject a missing count."""
        model = nn.Linear(1, 1, bias=False)
        model.weight.data.fill_(1)
        compiler = GraphCompiler(
            model, _loss, PassConfig(fsdp_enabled=False), device=torch.device("cpu"),
            optimizer=torch.optim.SGD(model.parameters(), lr=0.25),
        )
        x = torch.ones(1, 1)
        compiler.compile(x=x, local_token_count=5)
        compiler.train_step(x=x, local_token_count=2)
        compiler.train_step(x=x, local_token_count=0)
        self.assertEqual(compiler.last_gradient_divisor.item(), 1)
        self.assertEqual(model.weight.item(), 0.375)
        with self.assertRaisesRegex(ValueError, "local_token_count"):
            compiler.train_step(x=x)

    def test_mixed_updates(self):
        """Trace without mutating live state, then share one clip across heterogeneous leaves."""
        model = nn.Linear(3, 2)
        reference = copy.deepcopy(model)
        chain, eager = _chain(model), _chain(reference)
        compiler = GraphCompiler(model, _loss, PassConfig(fsdp_enabled=False, max_grad_norm=0.1),
                                 optimizer=chain, device=torch.device("cpu"))
        x = torch.arange(6, dtype=torch.float32).view(2, 3)
        compiler.compile(x=x)
        nodes = compiler.joint_graph.graph_module.graph.nodes
        self.assertFalse(any(node.target == "optimizer_local_token_count" for node in nodes))
        with self.assertRaisesRegex(ValueError, "local_token_count"):
            compiler.train_step(x=x, local_token_count=1)
        adam = chain.optimizers_dict["adamw"]
        self.assertFalse(adam.state)
        self.assertNotIn("step", adam.param_groups[0])
        for param, ref in zip(model.parameters(), reference.parameters(), strict=True):
            self.assertIsNone(param.grad)
            torch.testing.assert_close(param, ref, rtol=0, atol=0)
        for step in range(2):
            eager.zero_grad()
            expected = _loss(reference, x)
            expected.backward()
            norm = clip_grad_norm_(reference, 0.1)
            eager.step()
            loss, _ = compiler.train_step(x=x)
            torch.testing.assert_close(loss, expected, rtol=0, atol=0)
            torch.testing.assert_close(compiler.last_grad_norm, norm, rtol=0, atol=0)
            self.assertEqual(adam.param_groups[0]["step"], step + 1)
            for param, ref in zip(model.parameters(), reference.parameters(), strict=True):
                torch.testing.assert_close(param, ref, rtol=0, atol=0)
            for key, value in eager.optimizers_dict["adamw"].state[reference.weight].items():
                torch.testing.assert_close(adam.state[model.weight][key], value, rtol=0, atol=0)

    def test_muon_schedule(self) -> None:
        """Replay a mixed chain with changing Muon learning rates and persistent momentum."""
        model = nn.Linear(4, 3)
        reference = copy.deepcopy(model)

        def chain(module):
            return ChainedOptimizer(module, {
                "muon": Muon([module.weight], lr=0.01, weight_decay=0.1),
                "adamw": AdamW([module.bias], lr=0.01),
            })

        joint, eager = chain(model), chain(reference)
        compiler = GraphCompiler(model, _loss, PassConfig(fsdp_enabled=False), optimizer=joint,
                                 device=torch.device("cpu"))
        x = torch.arange(8, dtype=torch.float32).view(2, 4)
        for step, lr in enumerate((0.01, 0.003), 1):
            for opt in (joint, eager):
                opt.optimizers_dict["muon"].param_groups[0]["lr"] = lr
            eager.zero_grad()
            _loss(reference, x).backward()
            eager.step()
            compiler.train_step(x=x)
            leaf = joint.optimizers_dict["muon"]
            self.assertEqual(leaf.param_groups[0]["step"], step)
            torch.testing.assert_close(model.weight, reference.weight, rtol=0, atol=0)
            torch.testing.assert_close(model.bias, reference.bias, rtol=0, atol=0)
            torch.testing.assert_close(leaf.state[model.weight]["momentum_buffer"],
                                       eager.optimizers_dict["muon"].state[reference.weight]["momentum_buffer"],
                                       rtol=0, atol=0)

    def test_sinkhorn_groups(self) -> None:
        """Replay distinct group policies and changing LR with FP32 momentum on BF16 matrices."""
        def optimizer(model):
            return Sinkhorn([
                {"params": [model[0].weight]},
                {"params": [model[1].weight], "nesterov": False, "steps": 3, "correction": 0.4},
            ])

        model = nn.Sequential(nn.Linear(3, 4, bias=False), nn.Linear(4, 2, bias=False)).bfloat16()
        reference = copy.deepcopy(model)
        joint, eager = optimizer(model), optimizer(reference)
        compiler = GraphCompiler(model, _loss, PassConfig(fsdp_enabled=False), optimizer=joint,
                                 device=torch.device("cpu"))
        x = torch.arange(6, dtype=torch.bfloat16).view(2, 3)
        compiler.compile(x=x)
        self.assertFalse(joint.state)
        for step, lr in enumerate((0.1, 0.025), 1):
            for opt in (joint, eager):
                opt.param_groups[0]["lr"] = lr
            eager.zero_grad()
            _loss(reference, x).backward()
            eager.step()
            compiler.train_step(x=x)
            for group in joint.param_groups:
                self.assertEqual(group["step"], step)
            for param, ref in zip(model.parameters(), reference.parameters(), strict=True):
                torch.testing.assert_close(param, ref, rtol=0, atol=0)
                slot = joint.state[param]["momentum_buffer"]
                self.assertEqual(slot.dtype, torch.float32)
                torch.testing.assert_close(slot, eager.state[ref]["momentum_buffer"], rtol=0, atol=0)

    def test_state_rebinding(self) -> None:
        """Reuse moments across steps and pick up restored or replaced slots."""
        param = nn.Parameter(torch.ones(2))
        adam = AdamW([param], lr=0.01)
        group, = bind_groups(adam, {param: None})
        group.trace()
        first = group.inputs()
        checkpoint = copy.deepcopy(adam.state_dict())
        adam.param_groups[0].update(lr=0.02, step=3)
        with patch("hyper_parallel.compile.tracer.optimizer_tracer.tree_flatten", side_effect=AssertionError):
            current = group.inputs()
        self.assertIs(current[0], first[0])
        self.assertEqual(current[-2], 0.02)
        self.assertEqual(current[-1].item(), 3)

        adam.load_state_dict(checkpoint)
        restored = group.inputs()
        self.assertIsNot(restored[0], first[0])
        self.assertIs(restored[0], adam.state[param]["exp_avg"])
        adam.state[param]["exp_avg_sq"] = torch.ones_like(param)
        self.assertIs(group.inputs()[1], adam.state[param]["exp_avg_sq"])

    def test_sgd_static_option_guard(self):
        """Reject learning-rate changes that would otherwise replay a stale alpha."""
        model = nn.Linear(3, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.25, foreach=False)
        compiler = GraphCompiler(model, _loss, PassConfig(fsdp_enabled=False), optimizer=optimizer,
                                 device=torch.device("cpu"))
        x = torch.ones(2, 3)
        compiler.compile(x=x)
        optimizer.param_groups[0]["lr"] = 0.5
        with self.assertRaisesRegex(ValueError, "static options"):
            compiler.train_step(x=x)
