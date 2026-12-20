"""VideoCLIPDelta — an edit-delta CLIP reward for video-to-video."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch

from unirl.types.primitives import Image as ImagePrimitive
from unirl.types.primitives import Images, Video
from unirl.types.reward import RewardRequest

from ._batch import encode_clip_images, encode_clip_unique_prompts
from .pickscore import PickScoreRewardScorer, PickScoreSpec


class VideoCLIPDeltaScorer(PickScoreRewardScorer):
    """PickScore-to-target minus CLIP-similarity-to-source across sampled video frames."""

    canonical_model_name = "videoclipdelta"
    input_kind = "video"

    def __init__(self, *, config: "VideoCLIPDeltaSpec", base_device: str) -> None:
        self.lambda_source = float(config.lambda_source)
        self.num_score_frames = max(1, int(config.num_score_frames))
        self.source_sim_floor = float(config.source_sim_floor)
        super().__init__(config=config, base_device=base_device)

    def covers_prompt_video(self) -> bool:
        return True

    @staticmethod
    def _sample_frames(video: Video, k: int) -> List[ImagePrimitive]:
        """Slice K evenly-spaced ``[C, H, W]`` frames from a ``[T, C, H, W]`` video without CPU/PIL copies."""
        frames = video.frames
        if frames is None or frames.ndim != 4:
            raise ValueError(
                "VideoCLIPDeltaScorer: expected per-sample frames [T, C, H, W], got "
                f"{None if frames is None else tuple(frames.shape)}"
            )
        total = int(frames.shape[0])
        idx = torch.linspace(0, total - 1, steps=k).round().long().clamp_(0, total - 1).tolist()
        return [ImagePrimitive(pixels=frames[j]) for j in idx]

    def _compute_model_rewards(self, request: RewardRequest) -> List[float]:
        edited = request.generated.get("video")
        if edited is None:
            raise ValueError(
                "VideoCLIPDeltaScorer: request.generated['video'] is missing; this scorer needs input_kind='video'."
            )
        source = request.conditioning.get("video")
        if source is None:
            raise ValueError(
                "VideoCLIPDeltaScorer: request.conditioning['video'] is missing — the V2V condition video must reach "
                "the reward (only V2V recipes provide it). Use a V2V recipe, or switch back to VideoPickScoreScorer."
            )

        prompts = self.prompts(request)
        edited_videos = edited.to_list()
        source_videos = source.to_list()
        n = len(edited_videos)
        if len(source_videos) != n or len(prompts) != n:
            raise ValueError(
                f"VideoCLIPDeltaScorer: misaligned counts edited={n}, source={len(source_videos)}, "
                f"prompts={len(prompts)}."
            )
        if n == 0:
            return []

        k = self.num_score_frames
        videos_per_chunk = max(1, self.batch_size // k)

        with torch.no_grad():
            scale = self.model.logit_scale.exp().float() / 26.0
            edited_emb_parts: List[torch.Tensor] = []
            source_emb_parts: List[torch.Tensor] = []
            for start in range(0, n, videos_per_chunk):
                end = min(n, start + videos_per_chunk)
                edited_chunk = [f for v in edited_videos[start:end] for f in self._sample_frames(v, k)]
                source_chunk = [f for v in source_videos[start:end] for f in self._sample_frames(v, k)]
                edited_emb_parts.append(
                    encode_clip_images(
                        self.model, Images.from_list(edited_chunk), self._clip_tform, self.device, self.batch_size
                    )
                )
                source_emb_parts.append(
                    encode_clip_images(
                        self.model, Images.from_list(source_chunk), self._clip_tform, self.device, self.batch_size
                    )
                )
            edited_emb = edited_emb_parts[0] if len(edited_emb_parts) == 1 else torch.cat(edited_emb_parts, dim=0)
            source_emb = source_emb_parts[0] if len(source_emb_parts) == 1 else torch.cat(source_emb_parts, dim=0)
            text_emb = encode_clip_unique_prompts(
                self.model, self.processor, prompts, self.batch_size, self.device
            ).repeat_interleave(k, dim=0)

            text_cos = (text_emb * edited_emb).sum(dim=-1)
            source_cos = (edited_emb * source_emb).sum(dim=-1).clamp(min=self.source_sim_floor)
            text_align = (scale * text_cos).view(n, k).mean(dim=1)
            source_sim = (scale * source_cos).view(n, k).mean(dim=1)
            rewards = text_align - self.lambda_source * source_sim
        return rewards.float().cpu().tolist()


@dataclass
class VideoCLIPDeltaSpec(PickScoreSpec):
    """Typed config for the VideoCLIPDelta reward component."""

    lambda_source: float = 0.25
    source_sim_floor: float = 0.3
    num_score_frames: int = 3
