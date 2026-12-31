"""Stream-overlapped activation offload and persistent pinned state transfers for FSDP2/VeOmni."""

from __future__ import annotations

import weakref
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, List, Optional, Set, Tuple
from weakref import WeakKeyDictionary

import torch
from torch import Tensor, nn
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta

_PINNED_BUFFER_CACHE: WeakKeyDictionary[object, Dict[object, Tensor]] = WeakKeyDictionary()
# H20 profiling (12-layer Transformer, prior to param-view skipping): 1 in-flight D2H frame
# gave 1166.4 MB peak / 47.8 ms vs 2 frames at 1649.6 MB peak / 49.1 ms (+483.2 MB peak VRAM, no speedup).
_MAX_IN_FLIGHT_D2H_FRAMES = 1
_MAX_POOL_BYTES = 4 * 1024**3


def _normalize_device(device: object) -> torch.device:
    """Resolve bare ``cuda`` to the current CUDA device index so device equality checks match."""
    target = torch.device(device)
    if target.type == "cuda" and target.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return target


def _sync_devices(devices: Set[torch.device]) -> None:
    """Synchronize every CUDA device recorded in ``devices``."""
    for dev in devices:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)


def _contiguous_stride(shape: torch.Size) -> Tuple[int, ...]:
    """Return row-major contiguous stride for global ``shape``."""
    stride = [1] * len(shape)
    for idx in range(len(shape) - 2, -1, -1):
        stride[idx] = stride[idx + 1] * shape[idx + 1]
    return tuple(stride)


def _get_pinned_buffer(
    owner: object,
    key: object,
    shape: torch.Size,
    dtype: torch.dtype,
) -> Tensor:
    """Return a reusable pinned host buffer matching ``(shape, dtype)`` owned by ``owner``."""
    cache = _PINNED_BUFFER_CACHE.get(owner)
    if cache is None:
        cache = {}
        _PINNED_BUFFER_CACHE[owner] = cache
    buf = cache.get(key)
    if buf is None or buf.shape != shape or buf.dtype != dtype or not buf.is_pinned():
        buf = torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
        cache[key] = buf
    return buf


def _wrap_dtensor_local(tensor: DTensor, local: Tensor, *, contiguous_copy: bool) -> DTensor:
    """Wrap a moved local shard with ``tensor``'s ``DTensor`` spec without migrating back to CUDA."""
    spec = tensor._spec
    if contiguous_copy and not tensor.is_contiguous():
        meta = spec.tensor_meta
        if meta is not None:
            spec = DTensorSpec(
                mesh=spec.mesh,
                placements=spec.placements,
                tensor_meta=TensorMeta(
                    shape=meta.shape,
                    stride=_contiguous_stride(meta.shape),
                    dtype=meta.dtype,
                ),
            )
    with torch.no_grad():
        return DTensor(local.detach(), spec, requires_grad=tensor.requires_grad)


def _to_pinned_cpu_async(
    tensor: Tensor,
    *,
    owner: object,
    key: object,
    keep_alive: List[Tensor],
    touched_devices: Set[torch.device],
) -> Tensor:
    """Schedule a non-blocking GPU->pinned-CPU copy while preserving ``DTensor`` wrappers."""
    if tensor.is_meta:
        return tensor
    if isinstance(tensor, DTensor):
        local = tensor.to_local()
        if not local.is_cuda:
            return tensor
        touched_devices.add(local.device)
        need_contig = not local.is_contiguous()
        src = local.contiguous() if need_contig else local
        host = _get_pinned_buffer(owner, key, src.shape, src.dtype)
        host.copy_(src, non_blocking=True)
        keep_alive.append(src)
        return _wrap_dtensor_local(tensor, host, contiguous_copy=need_contig)
    if not tensor.is_cuda:
        return tensor
    touched_devices.add(tensor.device)
    src = tensor if tensor.is_contiguous() else tensor.contiguous()
    host = _get_pinned_buffer(owner, key, src.shape, src.dtype)
    host.copy_(src, non_blocking=True)
    keep_alive.append(src)
    return host


def _to_device_async(
    tensor: Tensor,
    device: torch.device,
    keep_alive: List[Tensor],
    touched_devices: Set[torch.device],
) -> Tensor:
    """Schedule a non-blocking pinned-CPU->GPU copy while preserving ``DTensor`` wrappers."""
    if tensor.is_meta:
        return tensor
    if isinstance(tensor, DTensor):
        local = tensor.to_local()
        if local.device == device:
            return tensor
        touched_devices.add(device)
        need_contig = not local.is_contiguous()
        src = local.contiguous() if need_contig else local
        dst = torch.empty(src.shape, dtype=src.dtype, device=device)
        dst.copy_(src, non_blocking=True)
        keep_alive.append(src)
        return _wrap_dtensor_local(tensor, dst, contiguous_copy=need_contig)
    if tensor.device == device:
        return tensor
    touched_devices.add(device)
    src = tensor if tensor.is_contiguous() else tensor.contiguous()
    dst = torch.empty(src.shape, dtype=src.dtype, device=device)
    dst.copy_(src, non_blocking=True)
    keep_alive.append(src)
    return dst


def offload_module_pinned(model: nn.Module) -> None:
    """Offload model params/grads/buffers to persistent pinned host memory using stable keys."""
    if not torch.cuda.is_available():
        model._apply(lambda t: t if t.is_meta else t.cpu())
        return

    id_to_key: Dict[int, Tuple[str, str]] = {}
    for name, param in model.named_parameters(remove_duplicate=True):
        id_to_key[id(param)] = (name, "param")
        if param.grad is not None:
            id_to_key[id(param.grad)] = (name, "grad")
    for name, buf in model.named_buffers(remove_duplicate=True):
        id_to_key[id(buf)] = (name, "buffer")

    keep_alive: List[Tensor] = []
    touched_devices: Set[torch.device] = set()
    active_keys: Set[object] = set()

    def _move(t: Tensor) -> Tensor:
        key: object = id_to_key.get(id(t), ("anon", str(id(t))))
        active_keys.add(key)
        return _to_pinned_cpu_async(
            t,
            owner=model,
            key=key,
            keep_alive=keep_alive,
            touched_devices=touched_devices,
        )

    try:
        model._apply(_move)
    finally:
        if keep_alive:
            _sync_devices(touched_devices)
            keep_alive.clear()
        cache = _PINNED_BUFFER_CACHE.get(model)
        if cache is not None:
            for stale in [k for k in cache if k not in active_keys]:
                del cache[stale]


def onload_module_pinned(model: nn.Module, device: object) -> None:
    """Onload model params/grads/buffers via ``non_blocking=True`` copies and sync before returning."""
    target = _normalize_device(device)
    if target.type != "cuda" or not torch.cuda.is_available():
        model._apply(lambda t: t if t.is_meta else t.to(target))
        return
    keep_alive: List[Tensor] = []
    touched_devices: Set[torch.device] = set()
    try:
        model._apply(lambda t: _to_device_async(t, target, keep_alive, touched_devices))
    finally:
        if keep_alive:
            _sync_devices(touched_devices)
            keep_alive.clear()


def move_optimizer_state_pinned(optimizer: torch.optim.Optimizer, device: object) -> None:
    """Move optimizer state via persistent pinned ``non_blocking=True`` copies and sync before returning."""
    target = _normalize_device(device)
    use_cuda = torch.cuda.is_available()
    keep_alive: List[Tensor] = []
    touched_devices: Set[torch.device] = set()
    active_keys: Set[object] = set()

    try:
        for group in optimizer.param_groups:
            step_target = target if group.get("capturable", False) or group.get("fused", False) else torch.device("cpu")
            for param in group["params"]:
                state = optimizer.state.get(param, {})
                for name, value in state.items():
                    if not isinstance(value, Tensor):
                        continue
                    dst = step_target if name == "step" else target
                    if not use_cuda or name == "step":
                        state[name] = value.to(dst)
                    elif dst.type == "cpu":
                        key = (id(param), name)
                        active_keys.add(key)
                        state[name] = _to_pinned_cpu_async(
                            value,
                            owner=optimizer,
                            key=key,
                            keep_alive=keep_alive,
                            touched_devices=touched_devices,
                        )
                    else:
                        state[name] = _to_device_async(value, dst, keep_alive, touched_devices)
    finally:
        if keep_alive:
            _sync_devices(touched_devices)
            keep_alive.clear()
        if use_cuda and target.type == "cpu":
            cache = _PINNED_BUFFER_CACHE.get(optimizer)
            if cache is not None:
                for stale in [k for k in cache if k not in active_keys]:
                    del cache[stale]


class _PinnedHostPool:
    """Byte-bounded best-fit pool of 1D pinned host buffers with CUDA-event reuse gating."""

    def __init__(self) -> None:
        self._free_bytes = 0
        self._free: Dict[torch.dtype, List[Tuple[Tensor, Optional[torch.cuda.Event]]]] = defaultdict(list)

    def _evict_oldest_ready(self, needed_bytes: int) -> None:
        """Drop oldest ready buffers until ``self._free_bytes + needed_bytes <= _MAX_POOL_BYTES``."""
        if self._free_bytes + needed_bytes <= _MAX_POOL_BYTES:
            return
        for bucket in self._free.values():
            idx = 0
            while idx < len(bucket) and self._free_bytes + needed_bytes > _MAX_POOL_BYTES:
                buf, ev = bucket[idx]
                if ev is None or ev.query():
                    self._free_bytes -= buf.nbytes
                    bucket.pop(idx)
                else:
                    idx += 1

    def acquire(self, shape: torch.Size, dtype: torch.dtype) -> Tuple[Tensor, Tensor]:
        """Return ``(view, backing_1d_buf)`` in pinned host memory, reusing ready buffers."""
        needed = shape.numel()
        max_fit = needed * 2
        bucket = self._free[dtype]
        best_idx = -1
        best_numel = max_fit + 1
        stale_idx = -1
        for idx in range(len(bucket) - 1, -1, -1):
            buf, ev = bucket[idx]
            if ev is not None and not ev.query():
                continue
            cap = buf.numel()
            if needed <= cap <= max_fit and cap < best_numel:
                best_idx = idx
                best_numel = cap
                if cap == needed:
                    break
            elif cap < needed and stale_idx < 0:
                stale_idx = idx
        if best_idx >= 0:
            base, _ = bucket.pop(best_idx)
            self._free_bytes -= base.nbytes
            return base[:needed].view(shape), base
        if stale_idx >= 0:
            evicted, _ = bucket.pop(stale_idx)
            self._free_bytes -= evicted.nbytes
        self._evict_oldest_ready(needed * dtype.itemsize)
        base = torch.empty(needed, dtype=dtype, device="cpu", pin_memory=True)
        return base.view(shape), base

    def release(self, base: Tensor, ready_event: Optional[torch.cuda.Event] = None) -> None:
        """Return ``base`` to the byte-bounded free list once ``ready_event`` has finished reading it."""
        if base.nbytes > _MAX_POOL_BYTES:
            return
        self._evict_oldest_ready(base.nbytes)
        if self._free_bytes + base.nbytes > _MAX_POOL_BYTES:
            return
        self._free[base.dtype].append((base, ready_event))
        self._free_bytes += base.nbytes


@dataclass
class _OffloadedEntry:
    """Metadata and buffers for one activation tensor offloaded to pinned host memory."""

    host_view: Tensor
    host_base: Tensor
    device: torch.device
    gpu_ref: Optional[Tensor] = None
    prefetched: Optional[Tensor] = None
    unpacked: bool = False


@dataclass
class _ActivationFrame:
    """Ordered group of activations saved during one wrapped block forward call."""

    entries: List[_OffloadedEntry] = field(default_factory=list)
    d2h_event: Optional[torch.cuda.Event] = None
    h2d_event: Optional[torch.cuda.Event] = None
    prefetched: bool = False
    remaining: int = 0


def _collect_param_storage_ptrs(block: nn.Module) -> Set[int]:
    """Return CUDA storage pointers for ``block``'s current (possibly unsharded) parameters."""
    ptrs: Set[int] = set()
    for param in block.parameters():
        local = param.to_local() if isinstance(param, DTensor) else param
        if local.is_cuda:
            ptrs.add(local.untyped_storage().data_ptr())
    return ptrs


def _attach_backward_hook(output: object, callback: Callable[[], None]) -> None:
    """Attach a one-shot backward pre-hook on the first grad-requiring tensor in ``output``."""
    fired = False

    def _on_grad(_grad: Tensor) -> None:
        nonlocal fired
        if not fired:
            fired = True
            callback()

    stack = [output]
    while stack:
        item = stack.pop()
        if isinstance(item, Tensor):
            if item.requires_grad:
                item.register_hook(_on_grad)
                return
        elif isinstance(item, (tuple, list)):
            stack.extend(reversed(item))
        elif isinstance(item, dict):
            stack.extend(reversed(list(item.values())))


class AsyncActivationOffloadController:
    """Layer-scheduled D2H/H2D stream-overlapped activation offload with backward prefetch."""

    def __init__(self) -> None:
        self._d2h_stream: Optional[torch.cuda.Stream] = None
        self._h2d_stream: Optional[torch.cuda.Stream] = None
        self._pool = _PinnedHostPool()
        self._last_frame: Optional[weakref.ReferenceType[_ActivationFrame]] = None
        self._pending_d2h: Deque[Tuple[torch.cuda.Event, List[Tensor]]] = deque()
        self._pending_h2d: Deque[Tuple[torch.cuda.Event, List[Tensor]]] = deque()

    def _ensure_streams(self, device: torch.device) -> Tuple[torch.cuda.Stream, torch.cuda.Stream]:
        if self._d2h_stream is None:
            self._d2h_stream = torch.cuda.Stream(device=device)
            self._h2d_stream = torch.cuda.Stream(device=device)
        elif self._d2h_stream.device != device:
            raise RuntimeError(
                "AsyncActivationOffloadController supports one CUDA device per instance; "
                f"got {device} after {self._d2h_stream.device}."
            )
        assert self._h2d_stream is not None
        return self._d2h_stream, self._h2d_stream

    def drain(self, *, synchronize: bool = False) -> None:
        """Release source/destination GPU refs whose async DMA transfers have completed."""
        if synchronize:
            for ev, _refs in self._pending_d2h:
                ev.synchronize()
            self._pending_d2h.clear()
            for ev, _refs in self._pending_h2d:
                ev.synchronize()
            self._pending_h2d.clear()
            return
        while self._pending_d2h and self._pending_d2h[0][0].query():
            self._pending_d2h.popleft()
        while len(self._pending_d2h) > _MAX_IN_FLIGHT_D2H_FRAMES:
            ev, _refs = self._pending_d2h.popleft()
            ev.synchronize()
        while self._pending_h2d and self._pending_h2d[0][0].query():
            self._pending_h2d.popleft()

    def _retire_frame(self, frame: Optional[_ActivationFrame]) -> None:
        """Detach ``frame`` GPU refs into the bounded D2H completion queue."""
        if frame is not None and frame.d2h_event is not None:
            gpu_refs: List[Tensor] = []
            for entry in frame.entries:
                if entry.gpu_ref is not None:
                    gpu_refs.append(entry.gpu_ref)
                    entry.gpu_ref = None
            if gpu_refs:
                self._pending_d2h.append((frame.d2h_event, gpu_refs))
        self.drain()

    def _prefetch_frame(self, frame_ref: weakref.ReferenceType[_ActivationFrame]) -> None:
        """Prefetch ``frame_ref`` activations onto GPU on ``h2d_stream`` ahead of backward."""
        self.drain()
        frame = frame_ref()
        if frame is None or frame.prefetched or not frame.entries:
            return
        frame.prefetched = True
        pending = [e for e in frame.entries if not e.unpacked and e.gpu_ref is None and e.prefetched is None]
        if not pending:
            return
        dev = pending[0].device
        compute_stream = torch.cuda.current_stream(dev)
        _, h2d_stream = self._ensure_streams(dev)
        # Allocate destinations on compute_stream and retain them until h2d_done completes.
        dsts = [torch.empty(e.host_view.shape, dtype=e.host_view.dtype, device=dev) for e in pending]
        alloc_ready = torch.cuda.Event()
        alloc_ready.record(compute_stream)
        with torch.cuda.stream(h2d_stream):
            h2d_stream.wait_event(alloc_ready)
            if frame.d2h_event is not None:
                h2d_stream.wait_event(frame.d2h_event)
            for entry, dst in zip(pending, dsts):
                dst.copy_(entry.host_view, non_blocking=True)
                entry.prefetched = dst
            h2d_done = torch.cuda.Event()
            h2d_done.record(h2d_stream)
            frame.h2d_event = h2d_done
        self._pending_h2d.append((h2d_done, dsts))

    def wrap_module(self, block: nn.Module) -> None:
        """Install stream-overlapped activation offload on ``block.forward`` without reference cycles."""
        orig_fwd = block.forward
        block_ref = weakref.ref(block)
        if getattr(orig_fwd, "__self__", None) is block:
            orig_func = orig_fwd.__func__

            def _invoke(*args: object, **kwargs: object) -> object:
                mod = block_ref()
                assert mod is not None
                return orig_func(mod, *args, **kwargs)

            call_orig: Callable[..., object] = _invoke
        else:
            call_orig = orig_fwd

        def _wrapped(*args: object, **kwargs: object) -> object:
            if not torch.is_grad_enabled() or not torch.cuda.is_available():
                return call_orig(*args, **kwargs)

            frame = _ActivationFrame()
            prev_frame = self._last_frame() if self._last_frame is not None else None
            d2h_device: Optional[torch.device] = None
            param_storage_ptrs: Optional[Set[int]] = None

            def _pack(tensor: Tensor) -> object:
                nonlocal d2h_device, param_storage_ptrs
                # Skip CPU/meta tensors, scalars, parameters, and DTensors (FSDP weights).
                if type(tensor) is not Tensor or not tensor.is_cuda or tensor.numel() <= 1:
                    return tensor
                if param_storage_ptrs is None:
                    mod = block_ref()
                    param_storage_ptrs = _collect_param_storage_ptrs(mod) if mod is not None else set()
                storage = tensor.untyped_storage()
                # Skip FSDP2 unsharded parameter views (freed via storage.resize_(0) in _post_forward)
                # and expanded broadcast views whose logical size exceeds their backing storage.
                if (
                    storage.data_ptr() in param_storage_ptrs
                    or storage.nbytes() < tensor.numel() * tensor.element_size()
                ):
                    return tensor
                dev = tensor.device
                d2h_stream, _ = self._ensure_streams(dev)
                # Detach so holding gpu_ref never creates a C++ autograd <-> Python cycle.
                src = tensor.detach()
                if not src.is_contiguous():
                    src = src.contiguous()
                host_view, host_base = self._pool.acquire(src.shape, src.dtype)
                ready = torch.cuda.Event()
                ready.record(torch.cuda.current_stream(dev))
                with torch.cuda.stream(d2h_stream):
                    d2h_stream.wait_event(ready)
                    host_view.copy_(src, non_blocking=True)
                # Guard src if call_orig raises or the final block output is discarded mid-D2H.
                src.record_stream(d2h_stream)
                d2h_device = dev
                entry = _OffloadedEntry(host_view=host_view, host_base=host_base, device=dev, gpu_ref=src)
                frame.entries.append(entry)
                frame.remaining += 1
                return (frame, entry)

            def _unpack(packed: object) -> Tensor:
                if not isinstance(packed, tuple):
                    return packed  # type: ignore[return-value]
                owner_frame, entry = packed
                assert isinstance(owner_frame, _ActivationFrame) and isinstance(entry, _OffloadedEntry)
                if entry.unpacked:
                    raise RuntimeError(
                        "AsyncActivationOffloadController does not support unpacking a saved activation "
                        "more than once (e.g. retain_graph=True)."
                    )
                entry.unpacked = True
                owner_frame.remaining -= 1
                compute_stream = torch.cuda.current_stream(entry.device)
                if entry.gpu_ref is not None:
                    d2h_ev = owner_frame.d2h_event
                    if d2h_ev is None:
                        # Mid-forward unpack (e.g. nested autograd.grad): gate reuse on live d2h_stream.
                        d2h_stream, _ = self._ensure_streams(entry.device)
                        d2h_ev = torch.cuda.Event()
                        d2h_ev.record(d2h_stream)
                    if not d2h_ev.query():
                        compute_stream.wait_event(d2h_ev)
                    result = entry.gpu_ref
                    entry.gpu_ref = None
                    self._pool.release(entry.host_base, d2h_ev)
                elif entry.prefetched is not None:
                    if owner_frame.h2d_event is not None:
                        compute_stream.wait_event(owner_frame.h2d_event)
                    result = entry.prefetched
                    entry.prefetched = None
                    self._pool.release(entry.host_base, owner_frame.h2d_event)
                else:
                    _, h2d_stream = self._ensure_streams(entry.device)
                    result = torch.empty(entry.host_view.shape, dtype=entry.host_view.dtype, device=entry.device)
                    alloc_ready = torch.cuda.Event()
                    alloc_ready.record(compute_stream)
                    with torch.cuda.stream(h2d_stream):
                        h2d_stream.wait_event(alloc_ready)
                        if owner_frame.d2h_event is not None:
                            h2d_stream.wait_event(owner_frame.d2h_event)
                        result.copy_(entry.host_view, non_blocking=True)
                        done = torch.cuda.Event()
                        done.record(h2d_stream)
                    compute_stream.wait_event(done)
                    self._pool.release(entry.host_base, done)
                if owner_frame.remaining == 0:
                    owner_frame.entries.clear()
                    self.drain()
                return result

            try:
                with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
                    out = call_orig(*args, **kwargs)
            except BaseException:
                if d2h_device is not None and frame.entries:
                    d2h_stream, _ = self._ensure_streams(d2h_device)
                    d2h_done = torch.cuda.Event()
                    d2h_done.record(d2h_stream)
                    frame.d2h_event = d2h_done
                    self._retire_frame(frame)
                raise

            if d2h_device is not None and frame.entries:
                d2h_stream, _ = self._ensure_streams(d2h_device)
                d2h_done = torch.cuda.Event()
                d2h_done.record(d2h_stream)
                frame.d2h_event = d2h_done
                self._retire_frame(prev_frame)
                self._last_frame = weakref.ref(frame)
                if prev_frame is not None:
                    target_ref = weakref.ref(prev_frame)
                    _attach_backward_hook(out, lambda ref=target_ref: self._prefetch_frame(ref))
            return out

        block.forward = _wrapped  # type: ignore[method-assign]


__all__ = [
    "AsyncActivationOffloadController",
    "move_optimizer_state_pinned",
    "offload_module_pinned",
    "onload_module_pinned",
]
