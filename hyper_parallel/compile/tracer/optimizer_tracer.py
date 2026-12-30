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
"""Trace local optimizer updates on isolated, storage-free inputs."""

import inspect
from copy import copy
from dataclasses import replace

import torch
from torch import fx
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils._pytree import tree_flatten

from hyper_parallel.core.optimizer.adamw import AdamW
from hyper_parallel.core.optimizer.dtensor_compat import to_local_if_dtensor
from hyper_parallel.core.optimizer.muon import Muon
from hyper_parallel.core.optimizer.sinkhorn import Sinkhorn


def _fake_like(param: torch.Tensor) -> torch.Tensor:
    return torch.empty_strided(param.shape, param.stride(), dtype=param.dtype, device=param.device)


class OptimizerGroup:
    """One independent update with ordered parameters, gradients and external inputs.

    State slots are local tensors with the parameter layout. The runtime binds
    them after restore. Only Python group fields need explicit writeback.
    """

    state_keys: tuple[str, ...] = ()
    static_keys: tuple[str, ...] = ()
    output_keys: tuple[str, ...] = ()

    def __init__(self, optimizer: torch.optim.Optimizer, index: int, gradients: dict) -> None:
        self._external_spec = None
        self._cached_slots: tuple[torch.Tensor, ...] | None = None
        self.optimizer = optimizer
        self.index = index
        group = optimizer.param_groups[index]
        self.params = tuple(p for p in group["params"] if p in gradients)
        self.state_params = self.params
        self._ids = tuple(map(id, group["params"]))
        self._options = tuple(group[key] for key in self.static_keys)

    def _scalars(self, group: dict) -> dict:
        return {}

    def inputs(self) -> list:
        """Resolve current moments and scalar fields in trace argument order."""
        group = self.optimizer.param_groups[self.index]
        if (tuple(map(id, group["params"])) != self._ids
                or tuple(group[key] for key in self.static_keys) != self._options):
            raise ValueError("Optimizer parameters or static options changed after tracing")
        scalars = self._scalars(group)
        if self._cached_slots is not None and self._slots_current():
            return [*self._cached_slots, *scalars.values()]
        return self._bind_inputs(scalars)

    def _slots_current(self) -> bool:
        # Restores can replace an individual moment without replacing optimizer.state.
        if not self.state_keys:
            return True
        index = 0
        for param in self.state_params:
            state = self.optimizer.state.get(param)
            if state is None:
                return False
            for key in self.state_keys:
                if state.get(key) is not self._cached_slots[index]:
                    return False
                index += 1
        return True

    def _new_slot(self, param):
        return torch.zeros_like(param)

    def _slot_dtype(self, param):
        return param.dtype

    def _bind_inputs(self, scalars: dict) -> list:
        states = []
        for param in self.state_params:
            if not self.state_keys:
                states.append({})
                continue
            state = self.optimizer.state[param]
            if not state:
                state.update({key: self._new_slot(param) for key in self.state_keys})
            for key in self.state_keys:
                slot = state[key]
                if slot.shape != param.shape or slot.dtype != self._slot_dtype(param) or slot.device != param.device:
                    raise ValueError(f"Optimizer state {key} does not match the local parameter shard")
            states.append({key: state[key] for key in self.state_keys})
        values, spec = tree_flatten((states, scalars))
        if spec != self._external_spec:
            raise ValueError("Optimizer state structure changed after tracing")
        # The trace orders state slots by parameter and key, followed by flat group scalars.
        self._cached_slots = tuple(values[:len(self.state_params) * len(self.state_keys)])
        return values

    def commit(self, outputs: list) -> None:
        """Publish host scalar results without replacing tensor state."""
        group = self.optimizer.param_groups[self.index]
        for key, value in zip(self.output_keys, outputs, strict=True):
            group[key] = value.item()

    @torch.no_grad()
    def trace(self) -> fx.Graph:
        """Trace the step body without running optimizer hooks or touching live storage."""
        shadow = copy(self.optimizer)
        group = dict(self.optimizer.param_groups[self.index])
        step = inspect.unwrap(type(shadow).step)

        def update(params, grads, states, scalars):
            shadow.param_groups = [dict(group, params=params, **scalars)]
            shadow.state = dict(zip(params, states, strict=True))
            for param, grad in zip(params, grads, strict=True):
                param.grad = grad
            step(shadow)
            return tuple(shadow.param_groups[0][key] for key in self.output_keys)

        with FakeTensorMode():
            params = [_fake_like(p) for p in self.params]
            grads = [_fake_like(p) for p in self.params]
            states = [{key: _fake_like(p) for key in self.state_keys} for p in self.params]
            scalars = self._example_scalars(group)
            _, self._external_spec = tree_flatten((states, scalars))
            traced = make_fx(update)(params, grads, states, scalars)
        return traced.graph

    @property
    def external_count(self) -> int:
        """Return the number of external placeholders in the traced input tree."""
        return self._external_spec.num_leaves

    def _example_scalars(self, group: dict) -> dict:
        return self._scalars(group)


class _AdamWGroup(OptimizerGroup):
    static_keys = ("betas", "weight_decay", "eps", "amsgrad", "maximize")
    output_keys = ("step",)

    def __init__(self, optimizer: AdamW, index: int, gradients: dict) -> None:
        super().__init__(optimizer, index, gradients)
        self.state_keys = ("exp_avg", "exp_avg_sq")
        if optimizer.param_groups[index]["amsgrad"]:
            self.state_keys += ("max_exp_avg_sq",)

    def _scalars(self, group: dict) -> dict:
        # The group counter is a Python integer in checkpoints. Keep it on
        # the host so publishing the updated counter never waits for the NPU.
        if isinstance(group["lr"], torch.Tensor):
            raise ValueError("Joint AdamW requires a Python learning rate")
        return {"lr": group["lr"], "step": torch.tensor(group.get("step") or 0, device="cpu")}

    def _example_scalars(self, group: dict) -> dict:
        return {"lr": torch.empty((), device="cpu"), "step": torch.empty((), dtype=torch.int64, device="cpu")}

    def trace(self) -> fx.Graph:
        """Lift LR through the tensor overload, then restore the eager scalar kernel ABI."""
        graph = super().trace()
        fused = [node for node in graph.nodes if node.target == torch.ops.aten._fused_adamw_.tensor_lr]
        if len(fused) != int(bool(self.params)):
            raise RuntimeError("AdamW trace did not preserve the dynamic learning-rate input")
        for node in fused:
            node.target = torch.ops.aten._fused_adamw_.default
        return graph


class _MuonShard:
    """Keep the global matrix metadata while tracing only local storage."""

    def __init__(self, param, data, grad):
        self.data = data
        self.grad = grad
        self.requires_grad = param.requires_grad
        self.shape = torch.Size(param.shape)
        self.local_shape = data.shape
        self.model_name = getattr(param, "model_name", None)
        if hasattr(param, "device_mesh"):
            self.device_mesh = param.device_mesh
            self.placements = param.placements

    def numel(self) -> int:
        """Return the global size used to plan NS batches."""
        return self.shape.numel()

    def to_local(self) -> torch.Tensor:
        """Return the trace input for this shard."""
        return self.data


def _broadcast(tensor, group, source):
    result = torch.ops._c10d_functional.broadcast(tensor, source, group.group_name)
    tensor.copy_(torch.ops._c10d_functional.wait_tensor(result))


class _TraceMuon(Muon):
    """Reuse the serial Muon schedule with functional collectives and explicit waits."""

    _functional_collectives = True

    @staticmethod
    def _launch_shard_axis_broadcasts(packed, pg, dim_idx, downstream_coords):
        for coord, (tensor, _) in packed.items():
            if coord[dim_idx + 1:] == downstream_coords:
                _broadcast(tensor, pg, coord[dim_idx])
        return []


class _MuonGroup(OptimizerGroup):
    """Trace owner-local momentum, shard exchange, Newton-Schulz and updates."""

    state_keys = ("momentum_buffer",)
    output_keys = ("step",)
    static_keys = ("weight_decay", "matched_adamw_rms", "momentum", "nesterov", "ns_steps",
                   "ns_variant", "ns_coefficients", "ns_epsilon", "zero_rms_scale_mode", "apply_lr_in_update")

    def __init__(self, optimizer: Muon, index: int, gradients: dict) -> None:
        super().__init__(optimizer, index, gradients)
        group = optimizer.param_groups[index]
        if group["apply_lr_in_update"] or optimizer.post_update_fn or optimizer.momentum_update_fn:
            raise ValueError("Joint Muon requires the standard momentum and parameter update")
        if len(self.params) != len(group["params"]):
            raise ValueError("Joint Muon requires a gradient for every matrix")
        owned = set(optimizer.unshard_params_by_group[index] + optimizer.shard_params_by_group[index])
        self.state_params = tuple(p for p in self.params if p in owned)

    def _scalars(self, group: dict) -> dict:
        if isinstance(group["lr"], torch.Tensor):
            raise ValueError("Joint Muon requires a Python learning rate")
        return {"alpha": -group["lr"], "decay": 1 - group["lr"] * group["weight_decay"],
                "step": torch.tensor(group.get("step") or 0, device="cpu")}

    def inputs(self) -> list:
        """Keep DTensor momentum in optimizer state and feed only its local storage to FX."""
        return [to_local_if_dtensor(value) for value in super().inputs()]

    def _update(self, params, grads, states, scalars):
        # The original optimizer owns the layout plan. Substitute trace inputs only
        # in the records consumed by this group, without rebuilding process groups.
        opt = self.optimizer
        shadow = object.__new__(_TraceMuon)
        shadow.__dict__.update(vars(opt))
        shards = {p: _MuonShard(p, data, grad) for p, data, grad in zip(self.params, params, grads, strict=True)}
        shadow.state = {shards[p]: state for p, state in zip(self.state_params, states, strict=True)}
        shadow._param_shard_metadata = {
            shards[p]: meta for p, meta in opt._param_shard_metadata.items() if p in shards
        }
        group = opt.param_groups[self.index]
        local = opt._hsdp_grouping[self.index][0]
        if local:
            updates = shadow._update_muon_momentum(group, [shards[p] for p in local])
            shadow._process_unshard_params(group, updates)
        for index, assignment in opt._step_assignments():
            if index != self.index:
                continue
            records = [replace(r, param=shards[r.param]) for r in assignment.all_records]
            shadow._process_serial_assignment(index, replace(assignment, all_records=records))
        return (scalars["step"] + 1,)

    @torch.no_grad()
    def trace(self) -> fx.Graph:
        """Lift the scalar foreach arguments on parameter writes, leaving momentum unchanged."""
        local = [to_local_if_dtensor(p) for p in self.params]
        slots = [to_local_if_dtensor(p) for p in self.state_params]
        with FakeTensorMode():
            states = [{"momentum_buffer": _fake_like(p)} for p in slots]
            scalars = self._scalars(self.optimizer.param_groups[self.index])
            _, self._external_spec = tree_flatten((states, scalars))

            def update(params, grads, buffers, fields):
                return self._update(params, grads, buffers, fields)

            graph = make_fx(update)([_fake_like(p) for p in local], [_fake_like(p) for p in local],
                                    states, scalars).graph
        placeholders = [node for node in graph.nodes if node.op == "placeholder"]
        params = dict(zip(placeholders[:len(local)], self.params, strict=True))
        alpha, decay = placeholders[-3:-1]
        updated = set()
        decayed = set()
        for node in graph.nodes:
            if node.target not in (torch.ops.aten._foreach_add_.List, torch.ops.aten._foreach_mul_.Scalar):
                continue
            if node.args[0][0] not in params:
                continue
            if node.target == torch.ops.aten._foreach_add_.List:
                node.kwargs = {"alpha": alpha}
                updated.update(params[node_input] for node_input in node.args[0])
            else:
                node.args = (node.args[0], decay)
                decayed.update(params[node_input] for node_input in node.args[0])
        # A decomposed foreach would otherwise silently freeze the trace-time LR.
        expected = {p for p, slot in zip(self.state_params, slots, strict=True) if slot.numel()}
        if not expected.issubset(updated) or (self.optimizer.param_groups[self.index]["weight_decay"]
                                              and not expected.issubset(decayed)):
            raise RuntimeError("Muon trace did not preserve the dynamic learning-rate inputs")
        return graph


def _sum_shards(value, groups):
    for group in groups:
        if value.numel():
            reduced = torch.ops._c10d_functional.all_reduce(value, "sum", group.group_name)
            value = torch.ops._c10d_functional.wait_tensor(reduced)
    return value


class _SinkhornGroup(OptimizerGroup):
    """Balance local matrices using the global shape and the partitioned norm axes."""

    state_keys = ("momentum_buffer",)
    output_keys = ("step",)
    static_keys = ("momentum", "nesterov", "steps", "eps", "tau")

    def _new_slot(self, param):
        return Sinkhorn._new_momentum(param)

    def _slot_dtype(self, param):
        return torch.float32

    def _scalars(self, group):
        if isinstance(group["lr"], torch.Tensor):
            raise ValueError("Joint Sinkhorn requires a Python learning rate")
        Sinkhorn._validate_group(group)
        return {"alpha": -group["lr"] * group["correction"],
                "step": torch.tensor(group.get("step") or 0, device="cpu")}

    def inputs(self) -> list:
        """Feed local storage while retaining the layout on checkpointed momentum."""
        return [to_local_if_dtensor(value) for value in super().inputs()]

    @torch.no_grad()
    def trace(self) -> fx.Graph:
        """Trace only tensor computations and lift the scalar coefficient of each parameter write."""
        group = self.optimizer.param_groups[self.index]
        local = [to_local_if_dtensor(p) for p in self.params]
        layouts = [(p.shape, Sinkhorn._norm_groups(p)) for p in self.params]

        def update(params, grads, states, scalars):
            for param, grad, state, (shape, groups) in zip(params, grads, states, layouts, strict=True):
                delta = Sinkhorn._balanced_update(grad, state["momentum_buffer"], group, shape, groups, _sum_shards)
                param.add_(delta)
            return (scalars["step"] + 1,)

        with FakeTensorMode():
            params = [_fake_like(p) for p in local]
            states = [{"momentum_buffer": torch.empty_like(p, dtype=torch.float32)} for p in params]
            scalars = self._scalars(group)
            _, self._external_spec = tree_flatten((states, scalars))
            graph = make_fx(update)(params, [_fake_like(p) for p in local], states, scalars).graph
        placeholders = [node for node in graph.nodes if node.op == "placeholder"]
        pending = set(placeholders[:len(local)])
        for node in graph.nodes:
            if node.target == torch.ops.aten.add_.Tensor and node.args[0] in pending:
                node.kwargs = {"alpha": placeholders[-2]}
                pending.remove(node.args[0])
        if pending:
            raise RuntimeError("Sinkhorn trace did not preserve the dynamic learning-rate input")
        return graph


class _SGDGroup(OptimizerGroup):
    static_keys = ("lr", "weight_decay", "maximize", "momentum", "foreach", "fused", "differentiable")

    def __init__(self, optimizer: torch.optim.SGD, index: int, gradients: dict) -> None:
        group = optimizer.param_groups[index]
        if (group["momentum"] or group["foreach"] or group["fused"] or group["differentiable"]
                or isinstance(group["lr"], torch.Tensor)):
            raise ValueError("Joint SGD requires plain SGD with a fixed scalar LR and no momentum")
        super().__init__(optimizer, index, gradients)


def bind_groups(optimizer: torch.optim.Optimizer, gradients: dict) -> list[OptimizerGroup]:
    """Select the step adapter without exposing optimizer types to the graph merger."""
    adapter = {
        AdamW: _AdamWGroup,
        Muon: _MuonGroup,
        Sinkhorn: _SinkhornGroup,
        torch.optim.SGD: _SGDGroup,
    }.get(type(optimizer))
    if adapter is None:
        raise TypeError(f"Unsupported joint optimizer: {type(optimizer).__name__}")
    if optimizer._optimizer_step_pre_hooks or optimizer._optimizer_step_post_hooks:
        raise ValueError("Joint optimizer tracing does not support step hooks")
    return [adapter(optimizer, i, gradients) for i in range(len(optimizer.param_groups))]
