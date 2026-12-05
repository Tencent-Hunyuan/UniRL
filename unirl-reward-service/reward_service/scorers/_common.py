"""Shared helpers for scorer implementations.

Keeps torch dtype mapping, weights path resolution, turn-splitting, and
data-URL image encoding in one place so individual scorers stay focused
on their model wiring.
"""

from __future__ import annotations

import base64
import io
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from PIL import Image

    from reward_service.scorers.base import ScoreItem


DEFAULT_VLLM_MM_LIMIT: dict[str, int] = {"image": 1}


_DTYPE_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def resolve_dtype(name: str) -> torch.dtype:
    """Translate a dtype string (`float32` / `float16` / `bfloat16`) into a torch dtype."""
    if name not in _DTYPE_MAP:
        raise ValueError(f"unknown dtype: {name!r}. expected one of {list(_DTYPE_MAP)}")
    return _DTYPE_MAP[name]


def resolve_model_path(model_name: str, weights_path: str | None) -> str:
    """Return weights_path if given, else fall back to model_name (HF hub id)."""
    return weights_path if weights_path else model_name


def split_last_turn(items: list["ScoreItem"]) -> tuple[list[str], list["Image.Image"]]:
    """Pull (text, image) from the last history turn of each item, returned as parallel lists."""
    texts: list[str] = []
    images: list = []
    for item in items:
        text, image = item.history[-1]
        texts.append(text)
        images.append(image)
    return texts, images


def _normalize_clip_features(output: object, modality: str) -> torch.Tensor:
    """Unwrap CLIP feature output across transformers 4.x/5.x and L2-normalize in float32."""
    feats = output if isinstance(output, torch.Tensor) else getattr(output, "pooler_output", None)
    if not isinstance(feats, torch.Tensor):
        raise TypeError(f"Unexpected CLIP {modality} feature output {type(output)}; expected Tensor or pooler_output.")
    return F.normalize(feats.float(), p=2, dim=-1)


def score_clip_pairs(
    model: Any,
    processor: Any,
    prompts: list[str],
    images: list["Image.Image"],
    device: torch.device,
    *,
    scale_divisor: float,
) -> list[float]:
    """Score paired (prompt, image) inputs with fixed max_length=77 padding, prompt deduplication, and O(B) dot product."""
    if len(prompts) != len(images):
        raise ValueError(f"Expected equal prompt/image counts, got prompts={len(prompts)} images={len(images)}.")
    if not prompts:
        return []
    unique_prompts: list[str] = []
    index_by_prompt: dict[str, int] = {}
    inverse: list[int] = []
    for prompt in prompts:
        idx = index_by_prompt.get(prompt)
        if idx is None:
            idx = len(unique_prompts)
            index_by_prompt[prompt] = idx
            unique_prompts.append(prompt)
        inverse.append(idx)

    image_inputs = processor(images=images, return_tensors="pt")
    image_inputs = {k: v.to(device=device, non_blocking=True) for k, v in image_inputs.items()}
    text_inputs = processor(
        text=unique_prompts,
        padding="max_length",
        truncation=True,
        max_length=77,
        return_tensors="pt",
    )
    text_inputs = {k: v.to(device=device, non_blocking=True) for k, v in text_inputs.items()}
    inverse_idx = torch.tensor(inverse, dtype=torch.long).to(device=device, non_blocking=True)

    image_embs = _normalize_clip_features(model.get_image_features(**image_inputs), "image")
    unique_text_embs = _normalize_clip_features(model.get_text_features(**text_inputs), "text")
    text_embs = unique_text_embs.index_select(0, inverse_idx)

    logit_scale = model.logit_scale.exp().float() / scale_divisor
    scores = logit_scale * (text_embs * image_embs).sum(dim=-1)
    return scores.cpu().tolist()


def image_to_data_url(image: "Image.Image", format: str = "JPEG", quality: int = 95) -> str:
    """Serialise a PIL image to a `data:image/...;base64,...` URL suitable for vLLM chat."""
    image = image.convert("RGB") if image.mode != "RGB" else image
    buf = io.BytesIO()
    save_kwargs: dict = {"format": format}
    if format.upper() == "JPEG":
        save_kwargs["quality"] = quality
    image.save(buf, **save_kwargs)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    mime = "image/jpeg" if format.upper() == "JPEG" else f"image/{format.lower()}"
    return f"data:{mime};base64,{b64}"


def build_vllm_llm_kwargs(
    model: str,
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.85,
    max_model_len: int | None = None,
    dtype: str = "bfloat16",
    enforce_eager: bool = False,
    swap_space: int = 4,
    quantization: str | None = None,
    seed: int | None = None,
    max_num_seqs: int = 256,
    trust_remote_code: bool = True,
    limit_mm_per_prompt: dict[str, int] | None = None,
    extra_llm_kwargs: dict[str, Any] | None = None,
) -> dict:
    """Assemble the kwargs dict for `vllm.LLM(**kwargs)`.

    All named fields below are always included in the result (unless
    their value is `None` and they are optional, like `max_model_len`).
    `extra_llm_kwargs` is merged last — last-writer-wins — so callers
    can override any named field or inject any other vLLM option from
    YAML. Collisions happen silently by design.
    """
    kwargs: dict = {
        "model": model,
        "trust_remote_code": trust_remote_code,
        "tensor_parallel_size": tensor_parallel_size,
        "gpu_memory_utilization": gpu_memory_utilization,
        "dtype": dtype,
        "enforce_eager": enforce_eager,
        "swap_space": swap_space,
        "max_num_seqs": max_num_seqs,
    }
    if max_model_len is not None:
        kwargs["max_model_len"] = max_model_len
    if quantization is not None:
        kwargs["quantization"] = quantization
    if seed is not None:
        kwargs["seed"] = seed
    if limit_mm_per_prompt is not None:
        kwargs["limit_mm_per_prompt"] = limit_mm_per_prompt
    if extra_llm_kwargs is not None:
        kwargs.update(extra_llm_kwargs)
    return kwargs
