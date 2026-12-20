"""VideoPickScore reward scorer — PickScore on ONE representative frame of a video."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import List

from unirl.types.primitives import Image as ImagePrimitive
from unirl.types.primitives import Images, Video
from unirl.types.reward import RewardRequest

from .pickscore import PickScoreRewardScorer, PickScoreSpec


class VideoPickScoreScorer(PickScoreRewardScorer):
    """PickScore applied to ONE frame of each video (``frame_selection``)."""

    canonical_model_name = "videopickscore"
    input_kind = "video"

    def __init__(self, *, config: "VideoPickScoreSpec", base_device: str) -> None:
        self.frame_selection = str(config.frame_selection)
        if self.frame_selection not in ("first", "middle"):
            raise ValueError(
                f"VideoPickScoreSpec.frame_selection must be 'first' or 'middle'; got {self.frame_selection!r}"
            )
        super().__init__(config=config, base_device=base_device)

    def covers_prompt_video(self) -> bool:
        return True

    @staticmethod
    def _select_frame_tensor(video: Video, which: str) -> ImagePrimitive:
        """Select one ``[C, H, W]`` frame from a ``[T, C, H, W]`` video without CPU/PIL round-trips."""
        frames = video.frames
        if frames is None or frames.ndim != 4:
            raise ValueError(
                "VideoPickScoreScorer expected per-sample frames [T, C, H, W], got "
                f"{None if frames is None else tuple(frames.shape)}."
            )
        channels = int(frames.shape[1])
        if channels not in (1, 3, 4):
            raise ValueError(f"Expected [T, C, H, W] with C in (1, 3, 4); got shape {tuple(frames.shape)}.")
        idx = (int(frames.shape[0]) // 2) if which == "middle" else 0
        return ImagePrimitive(pixels=frames[idx])

    def _compute_model_rewards(self, request: RewardRequest) -> List[float]:
        if request.is_video:
            videos = request.generated["video"].to_list()
            if not videos:
                return []
            selected = [self._select_frame_tensor(v, self.frame_selection) for v in videos]
            request = replace(request, generated={"image": Images.from_list(selected)})
        return super()._compute_model_rewards(request)


@dataclass
class VideoPickScoreSpec(PickScoreSpec):
    """Typed config for the VideoPickScore reward component."""

    frame_selection: str = "first"
