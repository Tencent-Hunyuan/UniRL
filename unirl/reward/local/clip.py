"""CLIP reward scorer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch

from unirl.reward.base import PromptRewardComponentSpec
from unirl.reward.local.device import resolve_device
from unirl.types.reward import RewardRequest

from ._batch import (
    build_clip_image_transform,
    encode_clip_images,
    encode_clip_unique_prompts,
    preprocess_images_batched,
)
from .base import LocalRewardBackend


class ClipRewardScorer(LocalRewardBackend):
    """CLIP similarity reward."""

    canonical_model_name = "clip"

    def __init__(self, *, config: "ClipSpec", base_device: str) -> None:
        super().__init__(
            device=resolve_device(config.device, base_device),
            batch_size=config.batch_size,
            prompt_source=config.prompt_source,
            model_id=config.model_id,
        )

    def _load_model(self) -> None:
        from transformers import CLIPModel, CLIPProcessor

        model_id = self.model_kwargs["model_id"]
        self.model = CLIPModel.from_pretrained(model_id).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self._clip_tform = build_clip_image_transform(self.processor.image_processor)
        self.model.eval()

    def _compute_model_rewards(self, request: RewardRequest) -> List[float]:
        images_prim = request.generated.get("image")
        if images_prim is None:
            raise ValueError("ClipRewardScorer requires generated images in RewardRequest.generated['image'].")
        prompts = self.prompts(request)
        if len(images_prim) != len(prompts):
            raise ValueError(
                f"ClipRewardScorer expected equal image/prompt counts, "
                f"got images={len(images_prim)} prompts={len(prompts)}."
            )
        if not prompts:
            return []

        with torch.no_grad():
            pixel_values = preprocess_images_batched(images_prim, self._clip_tform, self.device, self.batch_size)
            image_embs = encode_clip_images(self.model, pixel_values, self.batch_size)
            text_embs = encode_clip_unique_prompts(self.model, self.processor, prompts, self.batch_size, self.device)
            scale = self.model.logit_scale.exp().float() / 30.0
            scores = scale * (image_embs * text_embs).sum(dim=-1)
        return scores.cpu().tolist()


@dataclass
class ClipSpec(PromptRewardComponentSpec):
    """Typed config for the CLIP similarity reward component."""

    batch_size: int = 8
    device: str = "auto"
    model_id: str = "openai/clip-vit-large-patch14"
