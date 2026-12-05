"""HPSv2 reward scorer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.transforms.functional as TVF

from unirl.reward.base import PromptRewardComponentSpec
from unirl.reward.local.device import resolve_device
from unirl.types.reward import RewardRequest

from ._batch import _TensorNormalize, deduplicate_prompts, encode_images_batched
from .base import LocalRewardBackend


class _TensorResizeMaxSize(nn.Module):
    """Batched ``[B, C, H, W]`` equivalent of HPSv2 ``ResizeMaxSize`` preserving aspect ratio and zero padding."""

    def __init__(self, max_size: int, interpolation: T.InterpolationMode, fill: int = 0) -> None:
        super().__init__()
        self.max_size = int(max_size)
        self.interpolation = interpolation
        self.fill = fill

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        height, width = int(tensor.shape[-2]), int(tensor.shape[-1])
        scale = self.max_size / float(max(height, width))
        if scale != 1.0:
            new_h, new_w = round(height * scale), round(width * scale)
            tensor = TVF.resize(tensor, [new_h, new_w], self.interpolation)
        else:
            new_h, new_w = height, width
        pad_h = self.max_size - new_h
        pad_w = self.max_size - new_w
        if pad_h > 0 or pad_w > 0:
            tensor = TVF.pad(tensor, [pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2], fill=self.fill)
        return tensor


def _build_hpsv2_tensor_transform(preprocess_val: T.Compose) -> T.Compose:
    """Convert HPSv2's PIL validation pipeline (including ResizeMaxSize/MaskAwareNormalize) to batched tensor ops."""
    ops: List[nn.Module] = []
    has_resize = False
    has_norm = False
    for t in preprocess_val.transforms:
        cls_name = type(t).__name__
        if cls_name == "ResizeMaxSize":
            ops.append(_TensorResizeMaxSize(t.max_size, t.interpolation, t.fill))
            has_resize = True
        elif cls_name == "MaskAwareNormalize":
            ops.append(_TensorNormalize(t.normalize.mean, t.normalize.std))
            has_norm = True
        elif isinstance(t, (T.Resize, T.CenterCrop)):
            ops.append(t)
            has_resize = True
        elif isinstance(t, T.Normalize):
            ops.append(_TensorNormalize(t.mean, t.std))
            has_norm = True
        elif isinstance(t, T.ToTensor) or callable(t) and cls_name == "function":
            continue
        else:
            raise RuntimeError(f"Unsupported HPSv2 validation transform step: {cls_name}")
    if not (has_resize and has_norm):
        raise RuntimeError(
            f"HPSv2 validation transform missing resize or normalization: {[type(t).__name__ for t in preprocess_val.transforms]}"
        )
    return T.Compose(ops)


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
        self._hpsv2_tensor_tform = _build_hpsv2_tensor_transform(preprocess_val)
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
        idx = torch.tensor(inverse, dtype=torch.long).to(device=self.device, non_blocking=True)
        use_cuda_amp = torch.device(self.device).type == "cuda"

        with torch.no_grad():
            text_parts: List[torch.Tensor] = []
            with torch.amp.autocast("cuda", enabled=use_cuda_amp):
                image_features = encode_images_batched(
                    images_prim,
                    self._hpsv2_tensor_tform,
                    lambda img_chunk: self.model(image=img_chunk, text=None)["image_features"].float(),
                    self.device,
                    self.batch_size,
                )
                for i in range(0, len(unique_prompts), self.batch_size):
                    text_input = self._hpsv2_tokenizer(unique_prompts[i : i + self.batch_size]).to(
                        device=self.device, non_blocking=True
                    )
                    outputs = self.model(image=None, text=text_input)
                    text_parts.append(outputs["text_features"].float())

            unique_text_features = torch.cat(text_parts, dim=0)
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
