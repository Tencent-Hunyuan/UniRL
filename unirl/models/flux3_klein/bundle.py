"""Flux3KleinBundle — concrete weights holder for FLUX.3 Image Klein."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from unirl.models.types.bundle import Bundle
from unirl.utils.dtypes import parse_torch_dtype

from .config import Flux3KleinPipelineConfig


class Flux3KleinBundle(Bundle):
    """FLUX.3 Image Klein bundle: transformer + FLUX.2 VAE + Qwen3-VL text encoder."""

    def __init__(
        self,
        *,
        transformer: nn.Module,
        vae: nn.Module,
        text_encoder: nn.Module,
        processor: Any,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.transformer = transformer
        self.vae = vae
        self.text_encoder = text_encoder
        self.processor = processor
        self.dtype = dtype
        self.device = device

    @classmethod
    def from_config(cls, config: Flux3KleinPipelineConfig) -> "Flux3KleinBundle":
        """Load the components from a HuggingFace-layout checkpoint; see README Gotchas for the layout."""
        from diffusers import AutoencoderKLFlux2
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        from .vendor.transformer_flux3 import Flux3Transformer2DModel

        path = config.pretrained_model_ckpt_path
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = parse_torch_dtype(config.model_precision, field_name="model_precision")

        transformer = Flux3Transformer2DModel.from_pretrained(path, subfolder="transformer", torch_dtype=dtype)
        vae = AutoencoderKLFlux2.from_pretrained(path, subfolder="vae", torch_dtype=torch.float32)
        text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
            path, subfolder="text_encoder", torch_dtype=dtype
        )
        return cls(
            transformer=transformer.to(device),
            vae=vae.to(device).eval().requires_grad_(False),
            text_encoder=text_encoder.to(device).eval().requires_grad_(False),
            processor=AutoProcessor.from_pretrained(path, subfolder="text_encoder"),
            dtype=dtype,
            device=device,
        )


__all__ = ["Flux3KleinBundle"]
