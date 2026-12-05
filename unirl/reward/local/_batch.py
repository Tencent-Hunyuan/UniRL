"""Shared GPU preprocessing, prompt deduplication, and audio resampling helpers for local scorers."""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T

from unirl.types.primitives import Images


def extract_feature_tensor(output: object) -> torch.Tensor:
    """Unwrap a CLIP/CLAP feature output across transformers 4.x tensors and 5.x ModelOutputs."""
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, "last_hidden_state") and output.last_hidden_state is not None:
        return output.last_hidden_state[:, 0]
    if isinstance(output, (tuple, list)):
        return output[0]
    raise TypeError(f"Unexpected output format: {type(output)}")


def deduplicate_prompts(prompts: Sequence[str]) -> Tuple[List[str], List[int]]:
    """Return first-seen unique prompts and per-row inverse indices for batch-invariant prompt reuse."""
    unique: List[str] = []
    index_by_prompt: Dict[str, int] = {}
    inverse: List[int] = []
    for prompt in prompts:
        idx = index_by_prompt.get(prompt)
        if idx is None:
            idx = len(unique)
            index_by_prompt[prompt] = idx
            unique.append(prompt)
        inverse.append(idx)
    return unique, inverse


def _resolve_clip_size(size: object) -> object:
    if isinstance(size, int):
        return (size, size)
    if isinstance(size, dict):
        if "height" in size and "width" in size:
            return (size["height"], size["width"])
        if "shortest_edge" in size:
            return size["shortest_edge"]
    raise ValueError(f"Invalid size: {size}")


class _TensorNormalize(nn.Module):
    """Channel-wise ``(x - mean) / std`` with cached per-device buffers to avoid torchvision H2D syncs."""

    def __init__(self, mean: Sequence[float], std: Sequence[float]) -> None:
        super().__init__()
        std_vals = [float(s) for s in std]
        if any(s == 0.0 for s in std_vals):
            raise ValueError(f"Normalization std cannot contain zero; got {std_vals}.")
        self._mean_cpu = torch.tensor([float(m) for m in mean], dtype=torch.float32).view(1, -1, 1, 1)
        self._inv_std_cpu = torch.tensor([1.0 / s for s in std_vals], dtype=torch.float32).view(1, -1, 1, 1)
        self._cached_device: Optional[torch.device] = None
        self._mean_dev: Optional[torch.Tensor] = None
        self._inv_std_dev: Optional[torch.Tensor] = None

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        if self._cached_device != tensor.device or self._mean_dev is None or self._inv_std_dev is None:
            self._mean_dev = self._mean_cpu.to(device=tensor.device)
            self._inv_std_dev = self._inv_std_cpu.to(device=tensor.device)
            self._cached_device = tensor.device
        mean = self._mean_dev.to(dtype=tensor.dtype) if self._mean_dev.dtype != tensor.dtype else self._mean_dev
        inv_std = (
            self._inv_std_dev.to(dtype=tensor.dtype) if self._inv_std_dev.dtype != tensor.dtype else self._inv_std_dev
        )
        return (tensor - mean) * inv_std


def build_clip_image_transform(
    image_processor: object,
    *,
    interpolation: Optional[T.InterpolationMode] = None,
) -> T.Compose:
    """Build a tensor-native Resize/CenterCrop/Normalize pipeline matching a HF CLIP image processor."""
    cfg = image_processor.to_dict()
    if cfg.get("do_resize"):
        size = _resolve_clip_size(cfg.get("size"))
        resize = (
            T.Resize(size, interpolation=interpolation, antialias=True)
            if interpolation is not None
            else T.Resize(size, antialias=True)
        )
    else:
        resize = nn.Identity()
    crop = T.CenterCrop(_resolve_clip_size(cfg.get("crop_size"))) if cfg.get("do_center_crop") else nn.Identity()
    normalise = (
        _TensorNormalize(mean=image_processor.image_mean, std=image_processor.image_std)
        if cfg.get("do_normalize")
        else nn.Identity()
    )
    return T.Compose([resize, crop, normalise])


def normalize_rgb_batch(frames: torch.Tensor, device: torch.device | str) -> torch.Tensor:
    """Convert ``[N, C, H, W]`` uint8 or float ``[0, 1]``/``[0, 255]`` to float32 ``[N, 3, H, W]`` in ``[0, 1]``."""
    if frames.ndim != 4:
        raise ValueError(f"Expected 4D [N, C, H, W] frames tensor, got shape {tuple(frames.shape)}.")
    x = frames.detach().to(device=device, non_blocking=True)
    if not x.is_floating_point():
        x = x.float().div_(255.0).clamp_(0.0, 1.0)
    else:
        x = x.float()
        if x.numel() > 0:
            per_sample_max = x.amax(dim=(1, 2, 3), keepdim=True)
            scale = torch.where(per_sample_max > 1.0, x.new_full((), 1.0 / 255.0), x.new_full((), 1.0))
            x = (x * scale).clamp_(0.0, 1.0)
        else:
            x = x.clamp(0.0, 1.0)
    channels = int(x.shape[1])
    if channels == 1:
        x = x.repeat(1, 3, 1, 1)
    elif channels == 4:
        x = x[:, :3]
    elif channels != 3:
        raise ValueError(f"Expected 1, 3, or 4 image channels, got {channels} for shape {tuple(frames.shape)}.")
    return x


def encode_images_batched(
    images: Images,
    tform: Callable[[torch.Tensor], torch.Tensor],
    encode_fn: Callable[[torch.Tensor], torch.Tensor],
    device: torch.device | str,
    batch_size: int,
) -> torch.Tensor:
    """Preprocess and encode an ``Images`` batch one ``batch_size`` chunk at a time to bound GPU pixel memory."""
    n = len(images)
    if n == 0:
        return torch.empty((0, 0), dtype=torch.float32, device=device)

    shape_rows = [tuple(row) for row in images.image_shapes.tolist()]
    if len(set(shape_rows)) == 1:
        dense = images.to_dense()
        emb_parts: List[torch.Tensor] = []
        for i in range(0, n, batch_size):
            px = tform(normalize_rgb_batch(dense[i : i + batch_size], device))
            emb_parts.append(encode_fn(px))
        return emb_parts[0] if len(emb_parts) == 1 else torch.cat(emb_parts, dim=0)

    per_sample = images.to_list()
    buckets: Dict[Tuple[int, int, int], List[int]] = defaultdict(list)
    for idx, shape in enumerate(shape_rows):
        buckets[shape].append(idx)

    output: Optional[torch.Tensor] = None
    for indices in buckets.values():
        for start in range(0, len(indices), batch_size):
            chunk_indices = indices[start : start + batch_size]
            stacked = torch.stack([per_sample[i].pixels for i in chunk_indices], dim=0)
            px = tform(normalize_rgb_batch(stacked, device))
            emb = encode_fn(px)
            if output is None:
                output = torch.empty((n, *emb.shape[1:]), dtype=emb.dtype, device=emb.device)
            out_idx = torch.tensor(chunk_indices, dtype=torch.long).to(device=emb.device, non_blocking=True)
            output.index_copy_(0, out_idx, emb)
    return output


def encode_clip_unique_prompts(
    model: object,
    processor: object,
    prompts: Sequence[str],
    batch_size: int,
    device: torch.device | str,
) -> torch.Tensor:
    """Encode deduplicated CLIP prompts with fixed ``max_length=77`` padding for batch invariance."""
    unique_prompts, inverse = deduplicate_prompts(prompts)
    idx = torch.tensor(inverse, dtype=torch.long).to(device=device, non_blocking=True)
    emb_parts: List[torch.Tensor] = []
    for i in range(0, len(unique_prompts), batch_size):
        text_inputs = processor(
            text=unique_prompts[i : i + batch_size],
            padding="max_length",
            truncation=True,
            max_length=77,
            return_tensors="pt",
        )
        text_inputs = {k: v.to(device=device, non_blocking=True) for k, v in text_inputs.items()}
        text_embs = extract_feature_tensor(model.get_text_features(**text_inputs)).float()
        emb_parts.append(F.normalize(text_embs, p=2, dim=-1))
    unique_embs = torch.cat(emb_parts, dim=0)
    return unique_embs.index_select(0, idx)


def encode_clip_images(
    model: object,
    images: Images,
    tform: Callable[[torch.Tensor], torch.Tensor],
    device: torch.device | str,
    batch_size: int,
) -> torch.Tensor:
    """Preprocess and L2-normalize CLIP image embeddings per chunk without holding full pixel batches."""
    return encode_images_batched(
        images,
        tform,
        lambda px: F.normalize(extract_feature_tensor(model.get_image_features(pixel_values=px)).float(), p=2, dim=-1),
        device,
        batch_size,
    )


def batch_resample_mono(
    audio_list: Sequence[torch.Tensor],
    src_sample_rate: int,
    target_sample_rate: int,
) -> List[torch.Tensor]:
    """Sanitize, downmix to mono float32 on CPU, and batch-resample by length for exact batch invariance."""
    import torchaudio.functional as AF

    if not audio_list:
        return []

    mono_buckets: Dict[Tuple[torch.device, int], List[Tuple[int, torch.Tensor]]] = defaultdict(list)
    for idx, waveform in enumerate(audio_list):
        wf = waveform.detach().float()
        if wf.ndim == 2:
            ch_axis = 0 if wf.shape[0] <= wf.shape[1] else 1
            wf = wf.mean(dim=ch_axis)
        wf = wf.reshape(-1)
        mono_buckets[(wf.device, int(wf.shape[0]))].append((idx, wf))

    mono_cpu: List[Optional[torch.Tensor]] = [None] * len(audio_list)
    for (_, length), entries in mono_buckets.items():
        if length == 0:
            for idx, wf in entries:
                mono_cpu[idx] = wf.cpu()
            continue
        stacked = torch.stack([wf for _, wf in entries], dim=0)
        is_finite = torch.isfinite(stacked).all(dim=1, keepdim=True)
        stacked = torch.where(is_finite, stacked, torch.zeros_like(stacked)).cpu()
        for pos, (idx, _) in enumerate(entries):
            mono_cpu[idx] = stacked[pos]

    mono_list = [wf for wf in mono_cpu if wf is not None]
    if src_sample_rate == target_sample_rate:
        return mono_list

    length_buckets: Dict[int, List[int]] = defaultdict(list)
    for idx, wf in enumerate(mono_list):
        length_buckets[int(wf.shape[0])].append(idx)

    resampled: List[Optional[torch.Tensor]] = [None] * len(mono_list)
    for length, indices in length_buckets.items():
        if length == 0:
            for i in indices:
                resampled[i] = mono_list[i]
            continue
        stacked = torch.stack([mono_list[i] for i in indices], dim=0)
        out = AF.resample(stacked, orig_freq=src_sample_rate, new_freq=target_sample_rate)
        for pos, i in enumerate(indices):
            resampled[i] = out[pos]
    return [wf for wf in resampled if wf is not None]
