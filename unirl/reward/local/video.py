"""Video reward scorer."""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass
from typing import Any, List

import torch

from unirl.reward.base import PromptRewardComponentSpec, RewardBackend
from unirl.types.primitives import Image as ImagePrimitive
from unirl.types.primitives import Images, Texts, Video
from unirl.types.reward import RewardRequest, RewardResponse

from .registry import (
    resolve_builtin_reward_scorer_class,
    resolve_builtin_reward_spec_class,
)


class VideoRewardScorer(RewardBackend):
    """Specialized reward scorer for video generation."""

    input_kind = "video"

    def __init__(self, *, config: "VideoSpec", base_device: str) -> None:
        inner_model = str(config.inner_model_name).strip().lower()
        super().__init__(
            model_name=inner_model,
            batch_size=config.batch_size,
        )
        self.temporal_weight = config.temporal_weight
        self.alignment_weight = config.alignment_weight
        self.sample_frames = config.sample_frames

        inner_scorer_cls = resolve_builtin_reward_scorer_class(inner_model)
        inner_spec_cls = resolve_builtin_reward_spec_class(inner_model)
        inner_spec = inner_spec_cls()
        overrides = {
            field_name: getattr(config, field_name)
            for field_name in ("device", "batch_size", "prompt_source")
            if hasattr(inner_spec, field_name)
        }
        if overrides:
            inner_spec = dataclasses.replace(inner_spec, **overrides)
        self.frame_scorer = inner_scorer_cls(config=inner_spec, base_device=base_device)

    def compute_rewards(self, request: RewardRequest) -> RewardResponse:
        if not request.is_video:
            return self.frame_scorer.compute_rewards(request)

        start = time.time()
        videos_prim = request.generated.get("video")
        videos = [] if videos_prim is None else videos_prim.to_list()
        if not videos:
            return RewardResponse(
                rewards=[],
                component_rewards={"alignment": [], "temporal": []},
                successes=[],
                errors=[],
                compute_time=time.time() - start,
            )

        try:
            chunk_limit = max(1, int(getattr(self.frame_scorer, "batch_size", 1)))
            alignment_sums = [0.0] * len(videos)
            alignment_counts = [0] * len(videos)
            temporal_scores_t: List[torch.Tensor] = []

            chunk_frames: List[ImagePrimitive] = []
            chunk_video_ids: List[int] = []
            chunk_orig: List[str] = []
            chunk_gen: List[str] = []
            chunk_meta: List[Any] = []

            def _flush_chunk() -> None:
                if not chunk_frames:
                    return
                frame_request = RewardRequest(
                    generated={"image": Images.from_list(chunk_frames)},
                    original_prompt=None if request.original_prompt is None else Texts(texts=list(chunk_orig)),
                    generation_prompt=None if request.generation_prompt is None else Texts(texts=list(chunk_gen)),
                    metadata=None if request.metadata is None else list(chunk_meta),
                )
                frame_response = self.frame_scorer.compute_rewards(frame_request)
                if frame_response.successes and not all(frame_response.successes):
                    err = next((e for e in frame_response.errors if e), "frame scorer failed")
                    raise RuntimeError(f"VideoRewardScorer inner scorer failed: {err}")
                for vid, score in zip(chunk_video_ids, frame_response.rewards):
                    alignment_sums[vid] += float(score)
                    alignment_counts[vid] += 1
                chunk_frames.clear()
                chunk_video_ids.clear()
                chunk_orig.clear()
                chunk_gen.clear()
                chunk_meta.clear()

            for vid, video in enumerate(videos):
                temporal_scores_t.append(self._compute_temporal_consistency_tensor(video))
                sampled = self._sample_frame_tensors(video)
                orig_text = request.original_prompt.texts[vid] if request.original_prompt is not None else None
                gen_text = request.generation_prompt.texts[vid] if request.generation_prompt is not None else None
                meta_item = request.metadata[vid] if request.metadata is not None else None
                for j in range(int(sampled.shape[0])):
                    chunk_frames.append(ImagePrimitive(pixels=sampled[j]))
                    chunk_video_ids.append(vid)
                    if orig_text is not None:
                        chunk_orig.append(orig_text)
                    if gen_text is not None:
                        chunk_gen.append(gen_text)
                    if request.metadata is not None:
                        chunk_meta.append(meta_item)
                    if len(chunk_frames) >= chunk_limit:
                        _flush_chunk()
                del sampled
            _flush_chunk()

            target_dev = temporal_scores_t[0].device
            temporal_rewards = torch.stack([t.to(device=target_dev) for t in temporal_scores_t]).cpu().tolist()
            alignment_rewards = [s / c for s, c in zip(alignment_sums, alignment_counts)]
            rewards = [
                self.alignment_weight * a + self.temporal_weight * t
                for a, t in zip(alignment_rewards, temporal_rewards)
            ]

            return RewardResponse(
                rewards=rewards,
                component_rewards={"alignment": alignment_rewards, "temporal": temporal_rewards},
                successes=[True] * len(rewards),
                errors=[None] * len(rewards),
                compute_time=time.time() - start,
            )
        except Exception as e:
            return RewardResponse(
                rewards=[0.0] * len(videos),
                successes=[False] * len(videos),
                errors=[str(e)] * len(videos),
                compute_time=time.time() - start,
            )

    def _sample_frame_tensors(self, video: Video) -> torch.Tensor:
        """Sample ``self.sample_frames`` ``[K, C, H, W]`` frames normalized to ``[0, 1]`` without CPU/PIL sync."""
        frames = video.frames
        if frames is None or frames.ndim != 4:
            raise ValueError(
                f"VideoRewardScorer expected [T, C, H, W] frames, got {None if frames is None else tuple(frames.shape)}."
            )
        num_frames = int(frames.shape[0])
        indices = torch.linspace(0, num_frames - 1, self.sample_frames, device=frames.device).long()
        sampled = frames.index_select(0, indices).detach()
        if not sampled.is_floating_point():
            return sampled.float().div_(255.0).clamp_(0.0, 1.0)
        sampled_f = sampled.float()
        if frames.numel() > 0:
            video_max = frames.detach().float().amax()
            sampled_f = torch.where(video_max > 1.0, sampled_f / 255.0, sampled_f)
        return sampled_f.clamp(0.0, 1.0)

    @staticmethod
    def _compute_temporal_consistency_tensor(video: Video) -> torch.Tensor:
        """Compute scalar temporal consistency on ``video.frames`` without an immediate host sync."""
        frames = video.frames
        if int(frames.shape[0]) <= 1:
            return torch.tensor(1.0, dtype=torch.float32, device=frames.device)
        frames_f = frames.detach().float()
        avg_diff = (frames_f[:-1] - frames_f[1:]).abs().mean()
        return (1.0 - avg_diff).clamp(min=0.0)

    def load(self) -> None:
        self.frame_scorer.load()

    def offload(self) -> None:
        self.frame_scorer.offload()

    def onload(self) -> None:
        self.frame_scorer.onload()

    def dispose(self) -> None:
        self.frame_scorer.dispose()


@dataclass
class VideoSpec(PromptRewardComponentSpec):
    """Typed config for the Video reward component."""

    batch_size: int = 8
    device: str = "auto"
    inner_model_name: str = "pickscore"
    temporal_weight: float = 0.3
    alignment_weight: float = 0.7
    sample_frames: int = 8
