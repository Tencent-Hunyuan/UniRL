"""PickScore reward scorer."""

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
from ._batch import (
    extract_feature_tensor as _extract_tensor,
)
from .base import LocalRewardBackend


class PickScoreRewardScorer(LocalRewardBackend):
    """PickScore image-text alignment reward."""

    canonical_model_name = "pickscore"

    def __init__(self, *, config: "PickScoreSpec", base_device: str) -> None:
        super().__init__(
            device=resolve_device(config.device, base_device),
            batch_size=config.batch_size,
            prompt_source=config.prompt_source,
            processor_id=config.processor_id,
            model_id=config.model_id,
        )

    def _load_model(self) -> None:
        import torchvision.transforms as T
        from transformers import CLIPModel, CLIPProcessor

        processor_path = self.model_kwargs["processor_id"]
        model_path = self.model_kwargs["model_id"]

        self.processor = CLIPProcessor.from_pretrained(processor_path)
        self.model = CLIPModel.from_pretrained(model_path).eval().to(device=self.device, dtype=torch.float32)
        self._clip_tform = build_clip_image_transform(
            self.processor.image_processor,
            interpolation=T.InterpolationMode.BICUBIC,
        )

    def _compute_model_rewards(self, request: RewardRequest) -> List[float]:
        images_prim = request.generated.get("image")
        if images_prim is None:
            raise ValueError("PickScoreRewardScorer requires generated images in RewardRequest.generated['image'].")
        prompts = self.prompts(request)
        if len(images_prim) != len(prompts):
            raise ValueError(
                f"PickScoreRewardScorer expected equal image/prompt counts, "
                f"got images={len(images_prim)} prompts={len(prompts)}."
            )
        if not prompts:
            return []

        with torch.no_grad():
            scale = self.model.logit_scale.exp().float() / 26.0
            pixel_values = preprocess_images_batched(images_prim, self._clip_tform, self.device, self.batch_size)
            image_embs = encode_clip_images(self.model, pixel_values, self.batch_size)
            text_embs = encode_clip_unique_prompts(self.model, self.processor, prompts, self.batch_size, self.device)
            scores = scale * (text_embs * image_embs).sum(dim=-1)
        return scores.cpu().tolist()

    def compute_rewards_differentiable(
        self,
        images_tensor: torch.Tensor,
        prompts: List[str],
        records=None,
    ) -> torch.Tensor:
        """Differentiable PickScore: image tensor ``[B, C, H, W]`` in ``[0, 1]`` → ``[B]`` reward with ``grad_fn``."""
        del records
        if images_tensor.ndim != 4:
            raise ValueError(
                f"PickScore.compute_rewards_differentiable: expected [B, C, H, W], got {tuple(images_tensor.shape)}"
            )
        images_tensor = images_tensor.to(device=self.device, dtype=torch.float32)
        pixel_values = self._clip_tform(images_tensor)

        with torch.no_grad():
            scale = self.model.logit_scale.exp().float() / 26.0
            all_text_embs = encode_clip_unique_prompts(
                self.model, self.processor, prompts, self.batch_size, self.device
            )

        scores: List[torch.Tensor] = []
        for i in range(0, len(prompts), self.batch_size):
            px = pixel_values[i : i + self.batch_size]
            text_embs = all_text_embs[i : i + self.batch_size]
            image_embs = _extract_tensor(self.model.get_image_features(pixel_values=px))
            image_embs = image_embs / image_embs.norm(p=2, dim=-1, keepdim=True)
            scores.append(scale * (text_embs * image_embs).sum(dim=-1))

        return torch.cat(scores, dim=0)


@dataclass
class PickScoreSpec(PromptRewardComponentSpec):
    """Typed config for the PickScore reward component."""

    batch_size: int = 8
    device: str = "auto"
    processor_id: str = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
    model_id: str = "yuvalkirstain/PickScore_v1"
