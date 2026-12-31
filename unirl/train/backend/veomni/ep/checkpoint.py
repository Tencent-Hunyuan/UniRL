"""EP-aware full-state checkpoint helpers for the VeOmni backend."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.distributed as dist
from torch import nn

from unirl.train.backend.sharded_state import (
    StateDict,
    fresh_adamw_state,
    gather_optimizer_state_dict,
    gather_state_dict,
    load_model_state_dict,
    load_optimizer_state_dict,
)
from unirl.train.backend.veomni.ep.placement import (
    ep_named_parameters,
    gather_stacked_expert_block,
    materialize_local_block,
)

EP_CHECKPOINT_VERSION = 1


def gather_ep_model_state_dict(model: nn.Module) -> StateDict:
    """Gather a rank-0 full model state with complete stacked expert tensors."""
    full_state = gather_state_dict(model)
    ps = _parallel_state()
    rank0 = not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0

    for name, param in ep_named_parameters(model):
        local_block = materialize_local_block(param)
        _validate_local_shape(name, local_block, param)
        stacked = gather_stacked_expert_block(
            local_block,
            ep_size=ps.ep_size,
            ep_group=ps.ep_group,
        )
        if rank0:
            if name not in full_state:
                raise RuntimeError(f"EP checkpoint: model state is missing expert parameter {name!r}.")
            full_state[name] = stacked.detach().cpu()

    return full_state


def load_ep_model_state_dict(
    model: nn.Module,
    state_dict: StateDict,
    *,
    strict: bool,
) -> None:
    """Slice full expert tensors for this EP rank and load without broadcasting."""
    ps = _parallel_state()
    local_state = dict(state_dict)
    for name, param in ep_named_parameters(model):
        if name not in state_dict:
            if strict:
                raise RuntimeError(f"EP checkpoint: checkpoint is missing expert parameter {name!r}.")
            continue
        local_state[name] = _slice_stacked_block(
            name,
            state_dict[name],
            local_shape=tuple(param.shape),
            ep_size=ps.ep_size,
            ep_rank=ps.ep_rank,
        )

    load_model_state_dict(
        model,
        local_state,
        strict=strict,
        broadcast_from_rank0=False,
    )


def gather_ep_optimizer_state_dict(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> StateDict:
    """Gather rank-0 optimizer state with full stacked EP moments."""
    with fresh_adamw_state(optimizer):
        full_state = gather_optimizer_state_dict(model, optimizer)
        ps = _parallel_state()
        rank0 = not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0
        rank0_entries = full_state.get("state", {}) if rank0 else {}

        for name, param in ep_named_parameters(model):
            local_entry = optimizer.state.get(param, {})
            for state_name in sorted(local_entry):
                value = local_entry[state_name]
                if not isinstance(value, torch.Tensor) or value.ndim == 0:
                    continue
                if tuple(value.shape) != tuple(param.shape):
                    raise RuntimeError(
                        f"EP checkpoint: optimizer state {name!r}/{state_name!r} has "
                        f"shape {tuple(value.shape)}, expected parameter shape {tuple(param.shape)}."
                    )
                local_block = materialize_local_block(value)
                _validate_local_shape(f"{name}/{state_name}", local_block, param)
                stacked = gather_stacked_expert_block(
                    local_block,
                    ep_size=ps.ep_size,
                    ep_group=ps.ep_group,
                )
                if rank0:
                    entry = rank0_entries.get(name)
                    if entry is None or state_name not in entry:
                        raise RuntimeError(
                            f"EP checkpoint: gathered optimizer state is missing {name!r}/{state_name!r}."
                        )
                    entry[state_name] = stacked.detach().cpu()

    return full_state


def load_ep_optimizer_state_dict(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    state_dict: StateDict,
) -> None:
    """Slice full EP optimizer moments and reshard without rank-0 broadcast."""
    ps = _parallel_state()
    local_state = dict(state_dict)
    source_entries = state_dict.get("state", {})
    local_entries: Dict[str, object] = dict(source_entries)

    for name, param in ep_named_parameters(model):
        source_entry = source_entries.get(name)
        if source_entry is None:
            continue
        local_entry = dict(source_entry)
        for state_name, value in source_entry.items():
            if not isinstance(value, torch.Tensor) or value.ndim == 0:
                continue
            local_entry[state_name] = _slice_stacked_block(
                f"{name}/{state_name}",
                value,
                local_shape=tuple(param.shape),
                ep_size=ps.ep_size,
                ep_rank=ps.ep_rank,
            )
        local_entries[name] = local_entry

    local_state["state"] = local_entries
    load_optimizer_state_dict(
        model,
        optimizer,
        local_state,
        broadcast_from_rank0=False,
    )


def prepare_ep_dcp_state_dict(
    model: nn.Module,
    model_state: StateDict,
    optimizer_state: StateDict,
) -> Tuple[StateDict, StateDict, Dict[Tuple[str, ...], object]]:
    """Wrap EP-sharded model and optimizer tensors as global-shape 2D DTensors for DCP."""
    ps = _parallel_state()
    ep_mesh = ps.extra_parallel_fsdp_device_mesh["ep"]
    if ep_mesh is None or ep_mesh.mesh_dim_names is None or ep_mesh.mesh_dim_names[-1] != "ep":
        raise RuntimeError(
            f"EP DCP checkpoint: expected extra_parallel_fsdp_device_mesh['ep'] ending in 'ep', got {ep_mesh!r}."
        )

    wrapped_model: StateDict = dict(model_state)
    wrapped_optim: StateDict = dict(optimizer_state)
    has_state = "state" in optimizer_state
    source_entries = optimizer_state["state"] if has_state else {}
    if not isinstance(source_entries, dict):
        raise RuntimeError(
            f"EP DCP checkpoint: optimizer state['state'] must be a dict, got {type(source_entries).__name__}."
        )
    wrapped_entries: Dict[str, object] = dict(source_entries)
    templates: Dict[Tuple[str, ...], object] = {}

    for name, param in ep_named_parameters(model):
        if name in wrapped_model:
            value = wrapped_model[name]
            templates[("model", name)] = value
            wrapped_model[name] = _wrap_ep_dcp_tensor(name, value, ep_mesh=ep_mesh, ep_size=ps.ep_size)
        if name in source_entries:
            source_entry = source_entries[name]
            if not isinstance(source_entry, dict):
                raise RuntimeError(
                    f"EP DCP checkpoint: optimizer entry {name!r} must be a dict, got {type(source_entry).__name__}."
                )
            wrapped_entry = dict(source_entry)
            for state_name, value in source_entry.items():
                if not isinstance(value, torch.Tensor) or value.ndim == 0:
                    continue
                if tuple(value.shape) != tuple(param.shape):
                    raise RuntimeError(
                        f"EP DCP checkpoint: optimizer state {name!r}/{state_name!r} has "
                        f"shape {tuple(value.shape)}, expected parameter shape {tuple(param.shape)}."
                    )
                templates[("optim", name, state_name)] = value
                wrapped_entry[state_name] = _wrap_ep_dcp_tensor(
                    f"{name}/{state_name}", value, ep_mesh=ep_mesh, ep_size=ps.ep_size
                )
            wrapped_entries[name] = wrapped_entry

    if has_state:
        wrapped_optim["state"] = wrapped_entries
    return wrapped_model, wrapped_optim, templates


def restore_ep_dcp_state_dict(
    model_state: StateDict,
    optimizer_state: StateDict,
    templates: Dict[Tuple[str, ...], object],
) -> Tuple[StateDict, StateDict]:
    """Unwrap loaded global-shape EP DTensors back onto each parameter's native ``ep_fsdp`` mesh."""
    if not templates:
        return model_state, optimizer_state

    restored_model: StateDict = dict(model_state)
    restored_optim: StateDict = dict(optimizer_state)
    has_state = "state" in optimizer_state
    source_entries = optimizer_state["state"] if has_state else {}
    if not isinstance(source_entries, dict):
        raise RuntimeError(
            f"EP DCP checkpoint: optimizer state['state'] must be a dict, got {type(source_entries).__name__}."
        )
    restored_entries: Dict[str, object] = dict(source_entries)

    for key, template in templates.items():
        if key[0] == "model":
            name = key[1]
            restored_model[name] = _unwrap_ep_dcp_tensor(name, restored_model[name], template)
        elif key[0] == "optim":
            _, name, state_name = key
            raw_entry = restored_entries[name]
            if not isinstance(raw_entry, dict):
                raise RuntimeError(
                    f"EP DCP checkpoint: optimizer entry {name!r} must be a dict, got {type(raw_entry).__name__}."
                )
            entry = dict(raw_entry)
            entry[state_name] = _unwrap_ep_dcp_tensor(f"{name}/{state_name}", entry[state_name], template)
            restored_entries[name] = entry

    if has_state:
        restored_optim["state"] = restored_entries
    return restored_model, restored_optim


def _wrap_ep_dcp_tensor(name: str, value: object, *, ep_mesh, ep_size: int) -> object:
    from torch.distributed.tensor import DTensor, Shard

    if not isinstance(value, DTensor):
        raise RuntimeError(f"EP DCP checkpoint: expected DTensor for {name!r}, got {type(value).__name__}.")
    expected_dims = ep_mesh.mesh_dim_names[:-1]
    if value.device_mesh.mesh_dim_names != expected_dims:
        raise RuntimeError(
            f"EP DCP checkpoint: {name!r} has mesh dims {value.device_mesh.mesh_dim_names!r}, expected {expected_dims!r}."
        )
    for dim_idx, placement in enumerate(value.placements):
        if isinstance(placement, Shard) and placement.dim == 0 and value.device_mesh.size(dim_idx) > 1:
            raise RuntimeError(
                f"EP DCP checkpoint: {name!r} shards dim 0 across '{value.device_mesh.mesh_dim_names[dim_idx]}' "
                f"(size={value.device_mesh.size(dim_idx)}); same-axis Shard(0) over ({expected_dims}, 'ep') is unsupported."
            )
    global_shape = (value.shape[0] * ep_size, *value.shape[1:])  # [E_total, ...]
    global_stride = _contiguous_stride(global_shape)
    return DTensor.from_local(
        value.to_local(),
        ep_mesh,
        (*value.placements, Shard(0)),
        run_check=False,
        shape=torch.Size(global_shape),
        stride=global_stride,
    )


def _unwrap_ep_dcp_tensor(name: str, value: object, template: object) -> object:
    from torch.distributed.tensor import DTensor

    if not isinstance(value, DTensor) or not isinstance(template, DTensor):
        raise RuntimeError(
            f"EP DCP checkpoint: expected DTensor pair when restoring {name!r}, "
            f"got {type(value).__name__} and {type(template).__name__}."
        )
    return DTensor.from_local(
        value.to_local(),
        template.device_mesh,
        template.placements,
        run_check=False,
        shape=template.shape,
        stride=template.stride(),
    )


def _contiguous_stride(shape: Tuple[int, ...]) -> Tuple[int, ...]:
    if not shape:
        return ()
    strides = [1] * len(shape)
    for idx in range(len(shape) - 2, -1, -1):
        strides[idx] = strides[idx + 1] * shape[idx + 1]
    return tuple(strides)


def _parallel_state():
    from unirl.train.backend.veomni import _compat

    _compat.ensure_installed()
    from veomni.distributed.parallel_state import get_parallel_state

    ps = get_parallel_state()
    if not ps.ep_enabled or ps.ep_size <= 1:
        raise RuntimeError("EP checkpoint helper called while expert parallelism is disabled.")
    return ps


def _slice_stacked_block(
    name: str,
    value: object,
    *,
    local_shape: Tuple[int, ...],
    ep_size: int,
    ep_rank: int,
) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise RuntimeError(f"EP checkpoint: {name!r} must be a tensor, got {type(value).__name__}.")
    expected = (local_shape[0] * ep_size, *local_shape[1:])
    actual = tuple(value.shape)
    if actual != expected:
        if actual == local_shape:
            raise RuntimeError(
                f"EP checkpoint: {name!r} contains only one EP block {actual}; "
                "this checkpoint was written by the old corrupt full-state path "
                "and cannot recover the missing expert ranks."
            )
        raise RuntimeError(f"EP checkpoint: {name!r} has shape {actual}, expected full stacked shape {expected}.")
    start = ep_rank * local_shape[0]
    block = value[start : start + local_shape[0]].contiguous()
    if tuple(block.shape) != local_shape:
        raise RuntimeError(f"EP checkpoint: sliced {name!r} to {tuple(block.shape)}, expected {local_shape}.")
    return block


def _validate_local_shape(name: str, block: torch.Tensor, param: nn.Parameter) -> None:
    if tuple(block.shape) != tuple(param.shape):
        raise RuntimeError(
            f"EP checkpoint: materialized local block {name!r} has shape "
            f"{tuple(block.shape)}, expected {tuple(param.shape)}."
        )


__all__ = [
    "EP_CHECKPOINT_VERSION",
    "gather_ep_model_state_dict",
    "load_ep_model_state_dict",
    "gather_ep_optimizer_state_dict",
    "load_ep_optimizer_state_dict",
    "prepare_ep_dcp_state_dict",
    "restore_ep_dcp_state_dict",
]
