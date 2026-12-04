"""HPSv2 reward scorer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch
import torchvision.transforms as T

from unirl.reward.base import PromptRewardComponentSpec
from unirl.reward.local.device import resolve_device
from unirl.types.reward import RewardRequest

from ._batch import _TensorNormalize, deduplicate_prompts, preprocess_images_batched
from .base import LocalRewardBackend


class HPSv2RewardScorer(LocalRewardBackend):
    """HPSv2 image-text alignment reward."""

    canonical_model_name = "hpsv2"

    def __init__(self, *, config: "HPSv2Spec", base_device: str) -> None:
        super().__init__(
            device=resolve_device(config.device, base_device),
            batch_size=config.batch_size,
            prompt_source=config.prompt_source,
            open_clip_path=config.open_clip_path,
            checkpoint_path=config.checkpoint_path,
        )

    def _load_model(self) -> None:
        try:
            from hpsv2.src.open_clip import create_model_and_transforms, get_tokenizer
        except ImportError:
            raise ImportError("hpsv2 is required for HPSv2 reward")

        open_clip_path = self.model_kwargs.get("open_clip_path", "./hps_ckpt/open_clip_pytorch_model.bin")
        checkpoint_path = self.model_kwargs.get("checkpoint_path", "./hps_ckpt/HPS_v2.1_compressed.pt")

        model, _, preprocess_val = create_model_and_transforms(
            "ViT-H-14",
            open_clip_path,
            precision="amp",
            device=self.device,
            jit=False,
            force_quick_gelu=False,
            force_custom_text=False,
            force_patch_dropout=False,
            force_image_size=None,
            pretrained_image=False,
            image_mean=None,
            image_std=None,
            light_augmentation=True,
            aug_cfg={},
            output_dict=True,
            with_score_predictor=False,
            with_region_predictor=False,
        )

        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        model.load_state_dict(checkpoint["state_dict"])
        self._hpsv2_tokenizer = get_tokenizer("ViT-H-14")
        self._hpsv2_tensor_tform = T.Compose(
            [
                _TensorNormalize(t.mean, t.std) if isinstance(t, T.Normalize) else t
                for t in preprocess_val.transforms
                if isinstance(t, (T.Resize, T.CenterCrop, T.Normalize))
            ]
        )
        self.model = model.to(self.device)
        self.model.eval()

    def _compute_model_rewards(self, request: RewardRequest) -> List[float]:
        images_prim = request.generated.get("image")
        if images_prim is None:
            raise ValueError("HPSv2RewardScorer requires generated images in RewardRequest.generated['image'].")
        prompts = self.prompts(request)
        if len(images_prim) != len(prompts):
            raise ValueError(
                f"HPSv2RewardScorer expected equal image/prompt counts, "
                f"got images={len(images_prim)} prompts={len(prompts)}."
            )
        if not prompts:
            return []

        unique_prompts, inverse = deduplicate_prompts(prompts)
        use_cuda_amp = torch.device(self.device).type == "cuda"

        with torch.no_grad():
            pixel_values = preprocess_images_batched(
                images_prim, self._hpsv2_tensor_tform, self.device, self.batch_size
            )
            image_parts: List[torch.Tensor] = []
            text_parts: List[torch.Tensor] = []
            with torch.amp.autocast("cuda", enabled=use_cuda_amp):
                for i in range(0, int(pixel_values.shape[0]), self.batch_size):
                    img_chunk = pixel_values[i : i + self.batch_size]
                    outputs = self.model(image=img_chunk, text=None)
                    image_parts.append(outputs["image_features"].float())
                for i in range(0, len(unique_prompts), self.batch_size):
                    text_input = self._hpsv2_tokenizer(unique_prompts[i : i + self.batch_size]).to(
                        device=self.device, non_blocking=True
                    )
                    outputs = self.model(image=None, text=text_input)
                    text_parts.append(outputs["text_features"].float())

            image_features = torch.cat(image_parts, dim=0)
            unique_text_features = torch.cat(text_parts, dim=0)
            idx = torch.tensor(inverse, dtype=torch.long, device=unique_text_features.device)
            text_features = unique_text_features.index_select(0, idx)
            scores = (image_features * text_features).sum(dim=-1)

        return scores.cpu().tolist()


@dataclass
class HPSv2Spec(PromptRewardComponentSpec):
    """Typed config for the HPSv2 reward component."""

    batch_size: int = 8
    device: str = "auto"
    open_clip_path: str = "./hps_ckpt/open_clip_pytorch_model.bin"
    checkpoint_path: str = "./hps_ckpt/HPS_v2.1_compressed.pt"
