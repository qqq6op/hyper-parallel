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
"""Eight-NPU checks for padded/empty shards and bound optimizer checkpoints."""

import copy
import json
import os
from types import SimpleNamespace
from typing import Any, Optional, Union

import torch
import torch.distributed as dist
import torch_npu
from torch import nn

from hyper_parallel.compile import GraphCompiler, PassConfig
from hyper_parallel.components.optim.mixed_precision_optimizer import Float16OptimizerWithFloat16Params
from hyper_parallel.core.optimizer.optimizer import ChainedOptimizer, defer_replica_planning
from hyper_parallel.core.dtensor.device_mesh import DeviceMesh, init_device_mesh
from hyper_parallel.core.dtensor.dtensor import DTensor, SkipDTensorDispatch
from hyper_parallel.core.dtensor.layout import Layout
from hyper_parallel.core.dtensor.placement_types import Replicate, Shard, StridedShard
from hyper_parallel.core.optimizer import ReplicaDedupConfig, ShardedOptimizer, get_hyper_optimizer
from hyper_parallel.core.optimizer.dtensor_compat import to_local_if_dtensor
from hyper_parallel.core.optimizer.adamw import AdamW
from hyper_parallel.core.utils.clip_grad import clip_grad_norm_
from hyper_parallel.models.build_options import FSDP2Config, FSDP2MixedPrecisionConfig
from hyper_parallel.core.optimizer.muon import compute_muon_slice_scale, zeropower_via_newtonschulz5


def _clone_state(value: Any) -> Any:
    """Snapshot optimizer state while preserving DTensor layouts."""
    if isinstance(value, DTensor):
        return DTensor.from_local_with_layout(value.to_local().clone(), value.layout, shape=tuple(value.shape))
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, dict):
        return {key: _clone_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone_state(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone_state(item) for item in value)
    return value


def _relative(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """Measure the relative L2 error of a valid local shard."""
    if actual.numel() == 0:
        return 0.0
    return float(((actual.float() - expected.float()).norm() /
                  expected.float().norm().clamp_min(1e-30)).item())


def _run_case(mesh: DeviceMesh, dtype: torch.dtype, shape: tuple[int, int],
              tp_dim: Optional[int], headwise: bool = False) -> None:
    """Compare sharded Muon updates and checkpoint continuation with a full-matrix reference."""
    rank = dist.get_rank()
    dp_rank, tp_rank = mesh.get_coordinate()
    full_initial = torch.arange(shape[0] * shape[1], device='npu', dtype=torch.float32).view(shape) / 100
    if dtype == torch.bfloat16:
        full_initial = full_initial.to(dtype).float()
    source = full_initial
    tp_start, tp_size = 0, shape[tp_dim] if tp_dim is not None else 0
    if tp_dim is not None:
        chunk = (shape[tp_dim] + 1) // 2
        tp_start = min(tp_rank * chunk, shape[tp_dim])
        tp_size = min(chunk, shape[tp_dim] - tp_start)
        source = source.narrow(tp_dim, tp_start, tp_size)
    rows = (source.shape[0] + 3) // 4
    start = min(dp_rank * rows, source.shape[0])
    valid_rows = min(rows, source.shape[0] - start)
    local_shape = (valid_rows, source.shape[1])
    physical = torch.zeros((rows, source.shape[1]), dtype=dtype, device='npu')
    physical[:valid_rows].copy_(source.narrow(0, start, valid_rows))
    placements = ((StridedShard(0, 2), Shard(0)) if tp_dim == 0 else
                  (Shard(0), Shard(1)) if tp_dim == 1 else (Shard(0), Replicate()))
    layout = Layout.from_device_mesh(mesh)
    layout.set_placements(placements)
    layout.placement_to_tensor_map(2)
    layout.set_tensor_meta(shape, (shape[1], 1), dtype)

    def slice_full(full: torch.Tensor) -> torch.Tensor:
        """Select this rank's valid rows and columns from the reference matrix.

        Args:
            full: Global reference matrix.
        """
        if tp_dim is not None:
            full = full.narrow(tp_dim, tp_start, tp_size)
        return full.narrow(0, start, valid_rows)

    def make_optimizer(
        local: torch.Tensor,
    ) -> tuple[nn.Module, Union[ChainedOptimizer, Float16OptimizerWithFloat16Params]]:
        """Bind this rank's physical parameter to its global matrix layout.

        Args:
            local: Initial values of the padded local shard.
        """
        model = nn.Module()
        model.weight = nn.Parameter(local.clone())
        model.weight.model_name = 'weight'
        raw = get_hyper_optimizer(model, [model.weight], [], muon_kwargs={
            'muon_lr': 0.001, 'muon_weight_decay': 0.0, 'muon_momentum': 0.95,
            'muon_ns_steps': 5, 'muon_ns_variant': 'asym5',
        })
        if headwise:
            raw.optimizers_dict['muon'].reshape_fn = lambda name, inp: [inp.view(-1, 2, inp.shape[-1])]
        raw.defer_parameter_binding()
        optimizer = Float16OptimizerWithFloat16Params(raw, model) if dtype == torch.bfloat16 else raw
        specs = {model.weight: (layout, local_shape)}
        optimizer.bind_parameter_layouts(specs)
        return model, optimizer

    model, optimizer = make_optimizer(physical)
    reference = full_initial.clone()
    momentum = torch.zeros_like(reference)
    errors = []
    for step in range(3):
        full_grad = torch.sin(torch.arange(reference.numel(), device='npu').float() + step + 1).view(shape)
        full_grad = full_grad.to(dtype).float()
        direction = full_grad + momentum * 0.95
        momentum.mul_(0.95).add_(full_grad)
        direction.mul_(0.95).add_(full_grad)
        ns_input = direction.to(torch.bfloat16)
        if headwise:
            ns_input = ns_input.view(-1, 2, ns_input.shape[-1])
        update = zeropower_via_newtonschulz5(ns_input, 5)
        update.mul_(compute_muon_slice_scale(update, 0.2))
        reference.add_(update.reshape(shape).float(), alpha=-0.001)
        grad = torch.zeros_like(model.weight)
        grad[:valid_rows].copy_(slice_full(full_grad))
        model.weight.grad = grad
        with SkipDTensorDispatch(no_skip={torch.zeros_like}):
            optimizer.step()
        optimizer.zero_grad()
        param = optimizer.optimizer_param_by_model_param[model.weight]
        error = _relative(param.to_local(), slice_full(reference))
        errors.append(error)
        if error >= 1e-4:
            raise AssertionError(f'padded update failed on rank{rank}: {shape}, {placements}, {error}')
        if bool(torch.count_nonzero(model.weight[valid_rows:])):
            raise AssertionError(f'padding is nonzero on rank{rank}')
    state = _clone_state(optimizer.state_dict())
    restored_model, restored = make_optimizer(model.weight.detach())
    restored.load_state_dict(state)
    for target in (optimizer, restored):
        target.model.weight.grad = torch.zeros_like(target.model.weight)
        with SkipDTensorDispatch(no_skip={torch.zeros_like}):
            target.step()
        target.zero_grad()
    original = optimizer.optimizer_param_by_model_param[model.weight].to_local()
    recovered = restored.optimizer_param_by_model_param[restored_model.weight].to_local()
    if _relative(original, recovered) >= 1e-6:
        raise AssertionError(f'checkpoint continuation differs on rank{rank}')
    if rank == 0:
        print('SHARD_CHECK_PASSED', json.dumps({'dtype': str(dtype), 'shape': shape, 'tp_dim': tp_dim,
                                               'headwise': headwise, 'errors': errors}), flush=True)


def test_graph_optimizer_shard_layouts() -> None:
    """Compare matrix updates and bound-state continuation across eight NPUs."""
    torch_npu.npu.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('hccl')
    mesh = init_device_mesh('npu', (4, 2), mesh_dim_names=('fsdp_shard', 'tp'), rank_list=tuple(range(8)))
    for dtype in (torch.float32, torch.bfloat16):
        for shape, tp_dim, headwise in [((5, 6), None, False), ((6, 5), 1, False),
                                       ((9, 6), 0, False), ((8, 6), None, True)]:
            _run_case(mesh, dtype, shape, tp_dim, headwise)
    dist.barrier()
    dist.destroy_process_group()


def _joint_loss(model, value, target):
    loss = (model(value) - target).square().mean()
    return loss, {"mse": loss.detach()}


def _grouped_adamw(model):
    return AdamW([
        {"params": [model[2].weight, model[0].weight], "weight_decay": 0.1},
        {"params": [model[0].bias, model[2].bias, model.unused], "weight_decay": 0.0},
    ])


def _sharded_optimizer(model):
    with defer_replica_planning():
        chain = get_hyper_optimizer(model, [model[0].weight, model[2].weight],
                                    [{"params": [model[0].bias, model[2].bias]}],
                                    muon_kwargs={"lr": 0.01}, adamw_kwargs={"lr": 0.01})
    chain.defer_parameter_binding()
    return ShardedOptimizer(chain, ReplicaDedupConfig(), fp32=True)


def test_joint_sharded_optimizer() -> None:
    """Compare Flat and Whole updates with graph-external replica deduplication."""
    rank = int(os.environ["LOCAL_RANK"])
    torch_npu.npu.set_device(rank)
    dist.init_process_group("hccl")
    device = torch.device(f"npu:{rank}")
    torch.manual_seed(2026)
    model = nn.Sequential(nn.Linear(16, 31), nn.ReLU(), nn.Linear(31, 8)).to(device, torch.bfloat16)
    reference = copy.deepcopy(model)
    joint, eager = _sharded_optimizer(model), _sharded_optimizer(reference)
    config = SimpleNamespace(
        optimizer=SimpleNamespace(fp32_main_params=True),
        fsdp_config=FSDP2Config(wrapper_class=["Linear"], mix_precision=FSDP2MixedPrecisionConfig(
            param_dtype="bfloat16", reduce_dtype="float32", cast_forward_inputs=True,
        )),
    )

    def compiler_for(module, optimizer=None):
        passes = PassConfig(dp_mode="hsdp", fsdp_degree=2, max_grad_norm=0.1 if optimizer else 0.0)
        return GraphCompiler(module, _joint_loss, passes, device=device, trainer_config=config, optimizer=optimizer)

    compiler, baseline = compiler_for(model, joint), compiler_for(reference)
    try:
        for step in range(2):
            rng = torch.Generator().manual_seed(100 + rank + 10 * step)
            value = torch.randn(8, 16, generator=rng).to(device)
            target = torch.randn(8, 8, generator=rng).to(device)
            expected, _ = baseline.forward_backward(value=value, target=target)
            eager.bind_parameter_layouts(baseline.optimizer_parameter_layouts)
            norm = clip_grad_norm_(reference, 0.1, parameter_layouts=baseline.parameter_layouts)
            eager.step()
            eager.zero_grad()
            loss, _ = compiler.train_step(value=value, target=target)
            torch.testing.assert_close(loss, expected, rtol=0, atol=0)
            torch.testing.assert_close(compiler.last_grad_norm, norm, rtol=0, atol=0)
            for param, ref in zip(model.parameters(), reference.parameters(), strict=True):
                torch.testing.assert_close(param, ref, rtol=0, atol=0)
                owned, other = joint.shards[param].param, eager.shards[ref].param
                assert (owned is None) == (other is None)
                if owned is not None:
                    torch.testing.assert_close(to_local_if_dtensor(owned), to_local_if_dtensor(other), rtol=0, atol=0)
            for leaf, ref in zip(joint.chained_optimizers, eager.chained_optimizers, strict=True):
                assert len(leaf.state) == len(ref.state)
                for group, expected_group in zip(leaf.param_groups, ref.param_groups, strict=True):
                    assert group["step"] == expected_group["step"] == step + 1
                    for param, other in zip(group["params"], expected_group["params"], strict=True):
                        for key, slot in ref.state.get(other, {}).items():
                            torch.testing.assert_close(to_local_if_dtensor(leaf.state[param][key]),
                                                       to_local_if_dtensor(slot), rtol=0, atol=0)
        targets = {node.target for node in compiler.joint_graph.graph_module.graph.nodes}
        assert torch.ops._c10d_functional.broadcast in targets
        assert torch.ops._c10d_functional.all_gather_into_tensor in targets
        assert all(shard.dedup_size == 2 for shard in joint.shards.values())
    finally:
        compiler.close()
        baseline.close()
        dist.destroy_process_group()


def test_joint_fsdp_adamw() -> None:
    """Compare one FX step against graph FSDP followed by eager AdamW on the same shards."""
    rank = int(os.environ["LOCAL_RANK"])
    torch_npu.npu.set_device(rank)
    dist.init_process_group("hccl")
    try:
        for mode in ("fp32", "bf16_compute", "fp32_main", "fp16_main", "bf16_storage"):
            _check_joint_adamw(rank, mode)
        _check_joint_adamw(rank, "fp32", aclgraph_mode="static")
    finally:
        dist.destroy_process_group()


def _check_joint_adamw(rank: int, mode: str, aclgraph_mode: str = "off") -> None:
    """Check storage, gradient and optimizer state precision against graph + eager updates."""
    device = torch.device(f"npu:{rank}")
    torch.manual_seed(2026)
    width = 31 if mode == "fp16_main" else 32
    model = nn.Sequential(nn.Linear(16, width), nn.ReLU(), nn.Linear(width, 8)).to(device)
    model.register_parameter("unused", nn.Parameter(torch.ones(8, device=device)))
    main = mode in ("fp32_main", "fp16_main")
    config = None
    if mode != "fp32":
        precision = FSDP2MixedPrecisionConfig(
            param_dtype="float16" if mode == "fp16_main" else "bfloat16",
            reduce_dtype="float32", cast_forward_inputs=True,
        )
        config = SimpleNamespace(
            fsdp_config=FSDP2Config(wrapper_class=["Linear"], mix_precision=precision),
            optimizer=SimpleNamespace(fp32_main_params=main),
        )
    if mode == "fp16_main":
        model.half()
    elif main or mode == "bf16_storage":
        model.bfloat16()
    reference = copy.deepcopy(model)
    optimizer = _grouped_adamw(model)
    eager = _grouped_adamw(reference)
    eager_step = eager
    if main:
        chain = ChainedOptimizer(reference, {"adamw": eager})
        chain.defer_parameter_binding()
        eager_step = Float16OptimizerWithFloat16Params(chain, reference)
    joint_optimizer = optimizer
    if mode == "fp16_main":
        joint_chain = ChainedOptimizer(model, {"adamw": optimizer})
        joint_chain.defer_parameter_binding()
        joint_optimizer = Float16OptimizerWithFloat16Params(joint_chain, model)
    compiler = GraphCompiler(
        model, _joint_loss, PassConfig(max_grad_norm=0.1, aclgraph_mode=aclgraph_mode), device=device,
        optimizer=joint_optimizer, trainer_config=config,
    )
    update_dtype = torch.bfloat16 if mode == "bf16_storage" else torch.float32
    baseline = GraphCompiler(reference, _joint_loss, PassConfig(), device=device, trainer_config=config)
    for step in range(3):
        generator = torch.Generator().manual_seed(100 + rank + 10 * step)
        value = torch.randn(8, 16, generator=generator).to(device)
        target = torch.randn(8, 8, generator=generator).to(device)
        optimizer.param_groups[0]["lr"] = eager.param_groups[0]["lr"] = 0.001 / (step + 1)
        divisor = (4.0, 1.0, 100.0)[step]
        expected, _ = baseline.forward_backward(value=value, target=target)
        if main:
            eager_step.bind_parameter_layouts(baseline.optimizer_parameter_layouts)
        for param in reference.parameters():
            grad = getattr(param, "main_grad", None) if main else param.grad
            if grad is not None:
                assert grad.dtype == update_dtype
                grad.div_(divisor)
        norm = clip_grad_norm_(reference, 0.1, parameter_layouts=baseline.parameter_layouts)
        eager_step.step()
        eager_step.zero_grad()
        count = int(divisor) if rank == 0 else 0
        if step == 1:
            count = torch.tensor(count, device=device)
        loss, metrics = compiler.train_step(value=value, target=target, local_token_count=count)
        torch.testing.assert_close(compiler.last_grad_norm, norm, rtol=0, atol=0)
        assert compiler.last_gradient_divisor.item() == divisor
        torch.testing.assert_close(loss, expected, rtol=0, atol=0)
        torch.testing.assert_close(metrics["mse"], expected, rtol=0, atol=0)
        assert all(group["step"] == step + 1 for group in optimizer.param_groups)
        assert model[0].weight.shape == (16, 16)
        for param, ref in zip(model.parameters(), reference.parameters(), strict=True):
            assert param.grad is None
            torch.testing.assert_close(param, ref, rtol=0, atol=0)
            assert getattr(param, "main_grad", None) is None
        for group, expected_group in zip(optimizer.param_groups, eager.param_groups, strict=True):
            for param, ref in zip(group["params"], expected_group["params"], strict=True):
                assert param.dtype == update_dtype
                torch.testing.assert_close(param, ref, rtol=0, atol=0)
                if ref not in eager.state:
                    assert param not in optimizer.state
                    continue
                for key in ("exp_avg", "exp_avg_sq"):
                    torch.testing.assert_close(optimizer.state[param][key], eager.state[ref][key], rtol=0, atol=0)
    if aclgraph_mode != "off":
        wrappers = compiler.joint_graph.graph_module._aclgraph_wrappers  # pylint: disable=protected-access
        assert any(wrapper.graph is not None for wrapper in wrappers)
        compiler.close()
        baseline.close()
        return
    nodes = compiler.joint_graph.graph_module.graph.nodes
    assert sum(node.target == torch.ops.aten._fused_adamw_.default for node in nodes) == 2
    assert any("reduce_scatter" in str(node.target) for node in nodes)
    if main:
        assert any(node.target == torch.ops.aten.copy_.default for node in nodes)
    if rank == 0:
        print("JOINT_ADAMW_PASS", mode, flush=True)
