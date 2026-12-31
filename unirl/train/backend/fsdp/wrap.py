"""FSDP2 model wrapping."""

from __future__ import annotations

import logging
import socket
from typing import Any, Dict, Optional, Tuple

import torch
from torch import nn

from unirl.config.require import require
from unirl.train.configs import normalize_fsdp_mode, resolve_fsdp_mesh_shape
from unirl.utils.distributed_utils import find_dtensor_mesh
from unirl.utils.dtypes import parse_torch_dtype

logger = logging.getLogger(__name__)


def _clone_checkpoint_kwarg(value: Any) -> Any:
    """Snapshot mutable KV-cache mappings without duplicating tensor storage."""
    if not (hasattr(value, "key_cache") and hasattr(value, "value_cache")):
        return value
    cloned = type(value)(value.num_layers)
    # BAGEL cache updates replace per-layer entries; they do not mutate the
    # existing K/V tensors. Copying the mappings is therefore sufficient to
    # freeze replay state and avoids O(num_layers**2) tensor duplication.
    cloned.key_cache = dict(value.key_cache)
    cloned.value_cache = dict(value.value_cache)
    return cloned


def _checkpoint_with_kwarg_snapshots(function: Any, *args: Any, **kwargs: Any) -> Any:
    """Checkpoint mutable kwargs from a frozen call-time mapping snapshot."""
    from torch.utils import checkpoint as torch_checkpoint

    checkpoint_kwargs = {key: _clone_checkpoint_kwarg(value) for key, value in kwargs.items()}

    def run(*inner_args: Any, **inner_kwargs: Any) -> Any:
        call_kwargs = {key: _clone_checkpoint_kwarg(value) for key, value in inner_kwargs.items()}
        return function(*inner_args, **call_kwargs)

    return torch_checkpoint.checkpoint(run, *args, use_reentrant=False, **checkpoint_kwargs)


def fsdp_wrap(
    model: nn.Module,
    stage: Optional[object] = None,
    *,
    block_class_names: Optional[Tuple[str, ...]] = None,
    param_dtype: str = "bf16",
    cpu_offload: bool = False,
    mixed_precision: bool = True,
    cast_forward_inputs: bool = True,
    fsdp_mode: str = "full",
    hsdp_shard_size: int,
    reshard_after_forward: bool = True,
    forward_prefetch: bool = False,
    activation_checkpointing: bool = False,
    activation_offload: bool = False,
    ac_wrap_order: str = "outside",
    use_torch_compile: bool = False,
    master_dtype: Optional[str] = None,
    master_params: Tuple[torch.Tensor, ...] = (),
    root_wrap: bool = True,
    copy_engine_all_gather: bool = False,
) -> None:
    """Apply FSDP2 wrapping to the model.  No handle returned — DTensors"""
    from torch.distributed.fsdp import (
        CPUOffloadPolicy,
        FSDPModule,
        MixedPrecisionPolicy,
        fully_shard,
    )
    from torch.distributed.tensor import DTensor

    target_dtype = parse_torch_dtype(param_dtype, field_name="training.fsdp.param_dtype")
    trainable_dtype = (
        parse_torch_dtype(master_dtype, field_name="training.fsdp.master_dtype") if master_dtype is not None else None
    )
    require(
        ac_wrap_order in {"inside", "outside"},
        f"fsdp_wrap: ac_wrap_order must be 'inside' or 'outside', got {ac_wrap_order!r}",
    )

    fsdp_kwargs: Dict[str, object] = {
        "reshard_after_forward": bool(reshard_after_forward),
    }
    if mixed_precision:
        fsdp_kwargs["mp_policy"] = MixedPrecisionPolicy(
            param_dtype=target_dtype,
            reduce_dtype=torch.float32,
            cast_forward_inputs=bool(cast_forward_inputs),
        )
    if cpu_offload:
        fsdp_kwargs["offload_policy"] = CPUOffloadPolicy()

    mode = normalize_fsdp_mode(fsdp_mode)
    mesh = _create_device_mesh(mode, hsdp_shard_size=hsdp_shard_size)
    if mesh is not None:
        fsdp_kwargs["mesh"] = mesh

    if block_class_names is None:
        block_class_names = _discover_block_classes(model, stage)
    block_instances = _enumerate_block_instances(model, block_class_names)
    require(
        not activation_offload or bool(block_instances),
        "fsdp_wrap: activation_offload=True requires matching block_class_names; no blocks were found.",
    )

    casts = 0
    master_param_ids = {id(p) for p in master_params}
    # Keep trainable and EMA shadow masters at master_dtype.
    for p in model.parameters():
        if isinstance(p, DTensor) or not p.dtype.is_floating_point:
            continue  # already-wrapped params and ints never cast
        if trainable_dtype is not None and (p.requires_grad or id(p) in master_param_ids):
            dst = trainable_dtype
        elif not mixed_precision:
            dst = target_dtype
        else:
            continue
        if p.dtype != dst:
            p.data = p.data.to(dst)
            casts += 1

    if activation_checkpointing or activation_offload:
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
            CheckpointImpl,
            apply_activation_checkpointing,
            checkpoint_wrapper,
        )

        from unirl.train.backend.async_offload import AsyncActivationOffloadController

        block_ids = {id(layer) for layer in block_instances}
        wrapped_blocks: Dict[int, nn.Module] = {}
        offload_controller = AsyncActivationOffloadController() if activation_offload else None

        def wrap_block(block: nn.Module) -> nn.Module:
            wrapped = (
                checkpoint_wrapper(
                    block,
                    checkpoint_impl=CheckpointImpl.NO_REENTRANT,
                    checkpoint_fn=_checkpoint_with_kwarg_snapshots,
                )
                if activation_checkpointing
                else block
            )
            if offload_controller is not None:
                offload_controller.wrap_module(wrapped)
            wrapped_blocks[id(block)] = wrapped
            return wrapped

        if activation_checkpointing:
            apply_activation_checkpointing(
                model,
                checkpoint_wrapper_fn=wrap_block,
                check_fn=lambda module: id(module) in block_ids,
            )
        else:
            for layer in block_instances:
                wrap_block(layer)
        # Where fully_shard lands relative to the AC wrapper decides whether the
        # recompute re-enters FSDP's gather/cast hooks:
        #
        # * "outside" (default; fully_shard on the CheckpointWrapper, torchtitan
        #   order): hooks fire once per use, outside the checkpoint region. This
        #   matches the composition every pre-knob AC recipe ran — the old
        #   forward-monkeypatch checkpoint also recomputed without re-entering
        #   hooks — so untouched recipes keep their validated behavior.
        # * "inside" (fully_shard on the INNER block): the recompute goes through
        #   the module's __call__, re-running the pre-forward gather and the
        #   mp_policy cast. Opt in per recipe where this order was actually
        #   smoke-validated (the stacked BAGEL it2i consumer pins it).
        if not activation_checkpointing or ac_wrap_order == "outside":
            require(
                len(wrapped_blocks) == len(block_instances),
                f"fsdp_wrap: expected {len(block_instances)} activation wrappers, found {len(wrapped_blocks)}",
            )
            block_instances = tuple(wrapped_blocks[id(layer)] for layer in block_instances)
        if offload_controller is not None:
            model._unirl_activation_offload_controller = offload_controller

    for layer in block_instances:
        fully_shard(layer, **fsdp_kwargs)

    if root_wrap and not isinstance(model, FSDPModule):
        # Root-wrap leftover parameters but keep them materialized after forward.
        root_kwargs = dict(fsdp_kwargs)
        root_kwargs.pop("reshard_after_forward", None)
        fully_shard(model, **root_kwargs)
    else:
        # Reject trainable parameters outside FSDP groups to prevent rank drift.
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            stray = [n for n, p in model.named_parameters() if p.requires_grad and not isinstance(p, DTensor)]
            require(
                not stray,
                f"fsdp_wrap(root_wrap=false): {len(stray)} trainable param(s) sit outside "
                f"every fully_shard group (e.g. {stray[:3]}); their grads would never be "
                "DP-synced and replicas drift. Enable training.fsdp.root_wrap or freeze them.",
            )
        if not isinstance(model, FSDPModule) and any(isinstance(m, FSDPModule) for m in model.modules()):
            # Link child FSDP blocks under a parameterless FSDP root so they share
            # one _comm_ctx and recycle reduce-scatter input buffers across backward
            # while leaving leftover peripheral parameters unsharded at their stored dtype.
            buf_devices = [(buf, buf.device) for buf in model.buffers() if not buf.is_meta]
            unsharded_params = {p for p in model.parameters() if not isinstance(p, DTensor)}
            root_link_kwargs: Dict[str, object] = {
                "reshard_after_forward": False,
                "mp_policy": MixedPrecisionPolicy(cast_forward_inputs=False),
                "ignored_params": unsharded_params,
            }
            if mesh is not None:
                root_link_kwargs["mesh"] = mesh
            fully_shard(model, **root_link_kwargs)
            for buf, dev in buf_devices:
                if buf.device != dev:
                    buf.data = buf.to(dev)

    if copy_engine_all_gather:
        import torch.distributed as dist

        shard_group = mesh.get_group("dp_shard") if mesh is not None else None
        hosts = [None] * dist.get_world_size(shard_group)
        dist.all_gather_object(hosts, socket.gethostname(), group=shard_group)
        require(
            len(set(hosts)) == 1,
            "FSDP copy-engine all-gather requires each shard group to stay within one node; "
            f"this group spans hosts {sorted(set(hosts))}. Use hybrid mode with a node-local hsdp_shard_size.",
        )
        fsdp_modules = tuple(module for module in model.modules() if isinstance(module, FSDPModule))
        require(fsdp_modules, "FSDP copy-engine all-gather requires at least one fully-sharded module.")
        for fsdp_module in fsdp_modules:
            fsdp_module.set_symm_mem_for_comm("NCCL")

    if mode == "hybrid":
        _validate_hsdp_mesh(model, expected_mesh=mesh)

    if forward_prefetch:
        if not isinstance(model, FSDPModule):
            raise ValueError(
                "fsdp_wrap: forward_prefetch=True needs at least one FSDP-wrapped module so FSDP2 "
                "initializes the shared all-gather comm context, but neither blocks nor the root "
                "were wrapped (training.fsdp.root_wrap=False with no matched blocks)."
            )
        fsdp_groups = [
            m for m in model.modules() if isinstance(m, FSDPModule) and m._get_fsdp_state()._fsdp_param_groups
        ]
        for cur, nxt in zip(fsdp_groups, fsdp_groups[1:]):
            cur.set_modules_to_forward_prefetch([nxt])

    if use_torch_compile:
        for layer in block_instances:
            layer.forward = torch.compile(layer.forward)

    # Rollout may temporarily retain unsharded params across cached decode.
    model._unirl_fsdp_reshard_after_forward = fsdp_kwargs["reshard_after_forward"]
    finalize_fsdp_root_init(model)

    if _current_rank() == 0:
        logger.info(
            "fsdp_wrap: wrapped %d block(s) of class %r "
            "(%s, cpu_offload=%s, mixed_precision=%s, cast_forward_inputs=%s, reshard=%s, prefetch=%s, "
            "ac=%s, activation_offload=%s, compile=%s, dtype_casts=%d, master_dtype=%s, root_wrap=%s)",
            len(block_instances),
            tuple(block_class_names),
            fsdp_mode,
            cpu_offload,
            mixed_precision,
            cast_forward_inputs,
            reshard_after_forward,
            forward_prefetch,
            activation_checkpointing,
            activation_offload,
            use_torch_compile,
            casts,
            master_dtype,
            root_wrap,
        )


def _discover_block_classes(model: nn.Module, stage: object) -> Tuple[str, ...]:
    for cls in type(model).__mro__:
        attr = getattr(cls, "_no_split_modules", None)
        if attr:
            return tuple(str(n) for n in attr)
    leaf_source = stage
    while hasattr(leaf_source, "source"):
        leaf_source = leaf_source.source
    attr = getattr(type(leaf_source), "_no_split_modules", None)
    if attr:
        return tuple(str(n) for n in attr)
    if _current_rank() == 0:
        logger.warning(
            "fsdp_wrap: no block classes discovered for %r (stage %r). Falling back to root-only wrap.",
            type(model).__name__,
            type(leaf_source).__name__,
        )
    return ()


def _enumerate_block_instances(
    model: nn.Module,
    class_names: Tuple[str, ...],
) -> Tuple[nn.Module, ...]:
    if not class_names:
        return ()
    names = set(class_names)
    return tuple(m for _, m in model.named_modules() if type(m).__name__ in names)


def _create_device_mesh(fsdp_mode: str, *, hsdp_shard_size: int) -> Optional[object]:
    import torch.distributed as dist

    require(
        dist.is_available() and dist.is_initialized(),
        "fsdp_wrap requires an initialized default process group.",
    )
    mesh_shape = resolve_fsdp_mesh_shape(
        fsdp_mode,
        world_size=dist.get_world_size(),
        hsdp_shard_size=hsdp_shard_size,
    )
    if mesh_shape is None:
        return None

    from torch.distributed.device_mesh import init_device_mesh

    mesh = init_device_mesh(
        "cuda",
        mesh_shape,
        mesh_dim_names=("dp_replicate", "dp_shard"),
    )
    if _current_rank() == 0:
        logger.info("fsdp_wrap: %s mesh dp_replicate=%d x dp_shard=%d", fsdp_mode, *mesh_shape)
    return mesh


def _validate_hsdp_mesh(model: nn.Module, *, expected_mesh: object) -> None:
    """Confirm FSDP installed the requested HSDP mesh, rather than silently sharding flat."""
    actual_mesh = find_dtensor_mesh(model)
    require(
        actual_mesh is not None,
        "fsdp_wrap: hybrid mode produced no DTensor parameters; HSDP was not installed.",
    )
    expected = (
        () if expected_mesh.mesh_dim_names is None else expected_mesh.mesh_dim_names,
        expected_mesh.shape,
    )
    actual = (
        () if actual_mesh.mesh_dim_names is None else actual_mesh.mesh_dim_names,
        actual_mesh.shape,
    )
    require(
        actual == expected,
        f"fsdp_wrap: hybrid mode requested mesh {expected[0]}={expected[1]}, "
        f"but the wrapped parameters use {actual[0]}={actual[1]}.",
    )


def finalize_fsdp_root_init(model: nn.Module) -> None:
    """Initialize a parameterless FSDP root once sharded child parameters leave meta."""
    from torch.distributed.fsdp import FSDPModule

    if not isinstance(model, FSDPModule):
        return
    state = model._get_fsdp_state()
    if state._is_root is not None or state._fsdp_param_groups:
        return
    for module in model.modules():
        if not isinstance(module, FSDPModule):
            continue
        for param_group in module._get_fsdp_state()._fsdp_param_groups:
            if any(fsdp_param.sharded_param.is_meta for fsdp_param in param_group.fsdp_params):
                return
    state._lazy_init()


def _current_rank() -> int:
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        return int(dist.get_rank())
    return 0
