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
"""Inline traced optimizer groups after the final distributed gradients."""

import operator

import torch
import torch.distributed as dist
from torch import fx
from torch.ops import _c10d_functional

from hyper_parallel.compile.mixed_precision import GraphMixedPrecision
from hyper_parallel.compile.tracer.graph_tracer import JointGraph
from hyper_parallel.compile.tracer.optimizer_tracer import OptimizerGroup, bind_groups
from hyper_parallel.components.optim.mixed_precision_optimizer import Float16OptimizerWithFloat16Params
from hyper_parallel.core.optimizer.dtensor_compat import to_local_if_dtensor
from hyper_parallel.core.optimizer.optimizer import ChainedOptimizer
from hyper_parallel.core.optimizer.parameter_views import needs_parameter_layout
from hyper_parallel.core.utils.clip_grad import _per_tensor_norms


def _sum_across(graph: fx.Graph, value: fx.Node, group: str) -> fx.Node:
    reduced = graph.call_function(_c10d_functional.all_reduce, (value, "sum", group))
    return graph.call_function(_c10d_functional.wait_tensor, (reduced,))


def _clip_gradients(graph, gradients, layouts, max_norm, device, grad_dtypes, pp_group=None):
    """Match clip_grad_norm_ bucket order, reducing only over physical shard axes."""
    buckets = {}
    for param, grad in gradients.items():
        layout = layouts[param] if layouts is not None else None
        groups = []
        if layout is not None:
            for axis, placement in enumerate(layout.placements):
                if placement.is_partial():
                    raise ValueError("Joint clipping requires reduced gradients")
                if placement.is_shard():
                    groups.append(layout.mesh.get_group(axis))
        signature = tuple(tuple(dist.get_process_group_ranks(group)) for group in groups)
        buckets.setdefault(signature, (groups, []))[1].append(grad)

    total = graph.call_function(torch.zeros, ((),), {"dtype": torch.float32, "device": device})
    for groups, grads in buckets.values():
        norms = graph.call_function(_per_tensor_norms, (grads, 2.0, device))
        stacked = graph.call_function(torch.stack, (norms,))
        fp32 = graph.call_method("float", (stacked,))
        local = graph.call_function(torch.linalg.vector_norm, (fp32, 2.0))
        square = graph.call_function(operator.pow, (local, 2.0))
        for group in groups:
            square = _sum_across(graph, square, group.group_name)
        total = graph.call_function(operator.add, (total, square))
    norm = graph.call_function(operator.pow, (total, 0.5))
    if pp_group is not None:
        # Match clip_grad_norm_ rounding: reduce the squared stage norms after shard reductions.
        square = graph.call_function(operator.pow, (norm, 2.0))
        norm = graph.call_function(operator.pow, (_sum_across(graph, square, pp_group.group_name), 0.5))
    denominator = graph.call_function(operator.add, (norm, 1e-6))
    ratio = graph.call_function(operator.truediv, (max_norm, denominator))
    coefficient = graph.call_function(torch.clamp, (ratio,), {"max": 1.0})
    scales = {torch.float32: coefficient}
    norm_dtype = None
    for param, grad in gradients.items():
        dtype = grad_dtypes[param]
        norm_dtype = dtype if norm_dtype is None else torch.promote_types(norm_dtype, dtype)
        if dtype not in scales:
            scales[dtype] = graph.call_method("to", (coefficient, dtype))
        gradients[param] = graph.call_function(operator.mul, (grad, scales[dtype]))
    if norm_dtype is not None and norm_dtype != torch.float32:
        return graph.call_method("to", (norm, norm_dtype))
    return norm


def _inline_update(
    graph: fx.Graph, update: fx.Graph, inputs: list[fx.Node], external_count: int, index: int,
) -> tuple:
    """Map local parameters and final gradients, then lift the remaining state inputs."""
    placeholders = [node for node in update.nodes if node.op == "placeholder"]
    if len(placeholders) != len(inputs) + external_count:
        raise ValueError("Optimizer trace inputs do not match the runtime bindings")
    if any(node.op in ("get_attr", "call_module") for node in update.nodes):
        raise ValueError("Optimizer trace must lift all state and constants into explicit inputs")
    first_op = next(node for node in graph.nodes if node.op != "placeholder")
    with graph.inserting_before(first_op):
        external = [graph.placeholder(f"optimizer_{index}_{i}") for i in range(external_count)]
    mapping = dict(zip(placeholders, [*inputs, *external], strict=True))
    return tuple(graph.graph_copy(update, mapping))


class OptimizerPass:
    """Prepare gradients once and inline optimizer updates into the same FX graph."""

    def __init__(
        self, optimizer: torch.optim.Optimizer | ChainedOptimizer | Float16OptimizerWithFloat16Params,
        model: torch.nn.Module, fp32_main_params: bool,
    ) -> None:
        self._wrapper = None
        self._masters = ()
        if isinstance(optimizer, Float16OptimizerWithFloat16Params):
            self._wrapper = optimizer
            optimizer = optimizer.optimizer
            if optimizer.parameter_views is None:
                raise ValueError("Call defer_parameter_binding() before constructing the FP32 main wrapper")
        else:
            leaves = optimizer.chained_optimizers if isinstance(optimizer, ChainedOptimizer) else [optimizer]
            if fp32_main_params or any(needs_parameter_layout(leaf) for leaf in leaves):
                if not isinstance(optimizer, ChainedOptimizer):
                    optimizer = ChainedOptimizer(model, {"optimizer": optimizer})
                if optimizer.parameter_views is None:
                    optimizer.defer_parameter_binding()
                if fp32_main_params:
                    self._wrapper = Float16OptimizerWithFloat16Params(optimizer, model)
        self.optimizer = optimizer
        self._leaves = self._optimizers()
        self._counts = tuple(len(leaf.param_groups) for leaf in self._leaves)
        self._groups: list[OptimizerGroup] = []

    def _optimizers(self) -> tuple:
        if isinstance(self.optimizer, ChainedOptimizer):
            return tuple(self.optimizer.chained_optimizers)
        return (self.optimizer,)

    @property
    def needs_layouts(self) -> bool:
        """Whether a leaf needs final shard metadata before tracing."""
        return isinstance(self.optimizer, ChainedOptimizer) and self.optimizer.parameter_views is not None

    def bind_layouts(self, layouts: dict | None) -> None:
        """Reuse eager layout binding, including Muon ownership and FP32 master weights."""
        target = self._wrapper if self._wrapper is not None else self.optimizer
        target.bind_parameter_layouts(layouts)
        self._masters = tuple(
            binding.optimizer for binding in self.optimizer.parameter_views.bindings if binding.owns_storage
        )

    def _bind_updates(self, graph, parameters, gradients, grad_dtypes, first_op):
        """Trim padding only after the global gradient norm has been computed."""
        with graph.inserting_before(first_op):
            for index, main in enumerate(self._masters):
                parameters[main] = graph.placeholder(f"optimizer_main_{index}")
        for binding in self.optimizer.parameter_views.bindings:
            model, param = binding.model, binding.optimizer
            if not binding.owns_storage:
                parameters[param] = parameters[model]
            if model not in gradients:
                continue
            grad = gradients.pop(model)
            if binding.layout is not None and model.ndim and binding.local_shape[0] < model.shape[0]:
                rows = (0, 0, binding.local_shape[0])
                grad = graph.call_function(torch.ops.aten.slice.Tensor, (grad, *rows))
                if not binding.owns_storage:
                    parameters[param] = graph.call_function(torch.ops.aten.slice.Tensor, (parameters[model], *rows))
            if grad_dtypes[model] != param.dtype:
                grad = graph.call_method("to", (grad, param.dtype))
            gradients[param] = grad

    def _write_back(self, graph, parameters):
        """Restore storage padding and publish updated FP32 masters."""
        for binding in self.optimizer.parameter_views.bindings:
            model, param = binding.model, binding.optimizer
            target = parameters[model]
            if model.ndim and binding.local_shape[0] < model.shape[0]:
                rows = binding.local_shape[0]
                storage = parameters[param] if binding.owns_storage and binding.layout is None else target
                padding = graph.call_function(torch.ops.aten.slice.Tensor, (storage, 0, rows, model.shape[0]))
                graph.call_function(torch.ops.aten.zero_.default, (padding,))
                if binding.layout is not None and binding.owns_storage:
                    target = graph.call_function(torch.ops.aten.slice.Tensor, (target, 0, 0, rows))
            if binding.owns_storage:
                graph.call_function(torch.ops.aten.copy_.default, (target, parameters[param]))

    def apply(
        self, joint_graph: JointGraph, model: torch.nn.Module, layouts: dict | None,
        max_grad_norm: float, normalize_by_tokens: bool, token_groups: tuple[str, ...],
        precision: GraphMixedPrecision | None,
    ) -> None:
        """Normalize final gradients, optionally clip and append one update after all reductions."""
        module = joint_graph.graph_module
        graph = module.graph
        output = next(node for node in graph.nodes if node.op == "output")
        # PpPass slices state_fqns in place but keeps the original trace's parameter names.
        stage_state = set(joint_graph.state_fqns)
        names = [name for name in joint_graph.param_names if name in stage_state]
        count = len(names)
        expected = count + len(getattr(module, "loss_dict_keys", ()))
        schedule = getattr(module, "pp_schedule", None)
        if schedule is not None:
            # The schedule returns one tuple after accumulating all stage microbatches.
            with graph.inserting_before(output):
                loss, *values = [graph.call_function(operator.getitem, (output.args[0], i))
                                 for i in range(expected + 1)]
        else:
            loss, *values = output.args[0]
        if len(values) != expected:
            raise ValueError("Unexpected gradient outputs for joint training")
        placeholders = [node for node in graph.nodes if node.op == "placeholder"]
        state = dict(zip(joint_graph.state_fqns, placeholders[:len(joint_graph.state_fqns)], strict=True))
        named = dict(model.named_parameters())
        parameters = {p: state[name] for name, p in named.items()}
        gradients = {named[name]: grad for name, grad in zip(names, values[:count], strict=True)
                     if name not in joint_graph.unused_params}
        grad_dtypes = {p: p.dtype for p in gradients}
        if precision is not None and precision.policy.apply_grad_on_fp32_main_grad:
            # Match GraphCompiler._accumulate_grads: main_grad retains the reduction dtype.
            for name, param in named.items():
                if param in gradients:
                    compute, reduce = precision.parameter_dtypes[name]
                    grad_dtypes[param] = reduce or compute or param.dtype
        first_op = next(node for node in graph.nodes if node.op != "placeholder")
        with graph.inserting_before(first_op):
            divisor = graph.placeholder("optimizer_gradient_divisor")
        with graph.inserting_before(output):
            for token_group in token_groups:
                divisor = _sum_across(graph, divisor, token_group)
            if normalize_by_tokens:
                divisor = graph.call_function(torch.clamp_min, (divisor, 1))
            for param, grad in gradients.items():
                cast = graph.call_method("to", (grad, grad_dtypes[param]))
                gradients[param] = graph.call_function(torch.ops.aten.div.Tensor, (cast, divisor))
            norm = None
            if max_grad_norm:
                norm = _clip_gradients(
                    graph, gradients, layouts, max_grad_norm, next(model.parameters()).device, grad_dtypes,
                    schedule.pp_group if schedule is not None else None,
                )
            if self.needs_layouts:
                self._bind_updates(graph, parameters, gradients, grad_dtypes, first_op)
            results = self.append(module, parameters, gradients)
            if self.needs_layouts:
                self._write_back(graph, parameters)
        output.args = ((loss, divisor, norm, *results, *values[count:]),)
        graph.lint()
        module.recompile()

    def append(self, module: fx.GraphModule, parameters: dict, gradients: dict) -> list[fx.Node]:
        """Consume final parameter-keyed gradient nodes after normalization and clipping."""
        owned = [p for leaf in self._leaves for group in leaf.param_groups for p in group["params"]]
        if len(set(owned)) != len(owned):
            raise ValueError("Joint optimizers must own disjoint parameters")
        if any(p not in parameters for p in owned):
            raise ValueError("Optimizer parameter does not belong to the traced model")
        self._groups = [group for leaf in self._leaves for group in bind_groups(leaf, gradients)]
        results = []
        for index, group in enumerate(self._groups):
            inputs = [parameters[p] for p in group.params] + [gradients[p] for p in group.params]
            update = group.trace()
            outputs = _inline_update(module.graph, update, inputs, group.external_count, index)
            if len(outputs) != len(group.output_keys):
                raise ValueError("Optimizer trace outputs do not match the runtime bindings")
            results.extend(outputs)
        return results

    def inputs(self) -> list:
        """Bind current optimizer state after checkpoint restoration."""
        if self._optimizers() != self._leaves or tuple(len(leaf.param_groups) for leaf in self._leaves) != self._counts:
            raise ValueError("Optimizer composition changed after tracing")
        if self.needs_layouts:
            for binding in self.optimizer.parameter_views.bindings:
                if binding.model.data_ptr() != binding.storage_ptr:
                    raise RuntimeError("Model storage changed after optimizer parameter binding")
        masters = [to_local_if_dtensor(param) for param in self._masters]
        return [*masters, *(value for group in self._groups for value in group.inputs())]

    def commit(self, outputs: list) -> None:
        """Route scalar outputs back to the groups that produced them."""
        offset = 0
        for group in self._groups:
            end = offset + len(group.output_keys)
            group.commit(outputs[offset:end])
            offset = end
        # FX executes the step body without passing through LRScheduler's Python wrapper.
        for leaf in self._leaves:
            if getattr(leaf.step, "_wrapped_by_lr_sched", False):
                leaf._opt_called = True  # pylint: disable=protected-access
