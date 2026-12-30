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

import torch
from torch import fx
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils._pytree import tree_flatten

from hyper_parallel.core.optimizer.adamw import AdamW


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
        for param in self.params:
            state = self.optimizer.state.get(param)
            if state is None:
                return False
            for key in self.state_keys:
                if state.get(key) is not self._cached_slots[index]:
                    return False
                index += 1
        return True

    def _bind_inputs(self, scalars: dict) -> list:
        states = []
        for param in self.params:
            if not self.state_keys:
                states.append({})
                continue
            state = self.optimizer.state[param]
            if not state:
                state.update({key: torch.zeros_like(param) for key in self.state_keys})
            for key in self.state_keys:
                slot = state[key]
                if slot.shape != param.shape or slot.dtype != param.dtype or slot.device != param.device:
                    raise ValueError(f"Optimizer state {key} does not match the local parameter shard")
            states.append({key: state[key] for key in self.state_keys})
        values, spec = tree_flatten((states, scalars))
        if spec != self._external_spec:
            raise ValueError("Optimizer state structure changed after tracing")
        # The trace orders state slots by parameter and key, followed by flat group scalars.
        self._cached_slots = tuple(values[:len(self.params) * len(self.state_keys)])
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
    adapter = {AdamW: _AdamWGroup, torch.optim.SGD: _SGDGroup}.get(type(optimizer))
    if adapter is None:
        raise TypeError(f"Unsupported joint optimizer: {type(optimizer).__name__}")
    if optimizer._optimizer_step_pre_hooks or optimizer._optimizer_step_post_hooks:
        raise ValueError("Joint optimizer tracing does not support step hooks")
    return [adapter(optimizer, i, gradients) for i in range(len(optimizer.param_groups))]
