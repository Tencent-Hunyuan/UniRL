"""Audio-video / audio-text semantic alignment reward using Meta ImageBind."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

from unirl.reward.base import PromptRewardComponentSpec
from unirl.reward.local.device import resolve_device
from unirl.types.primitives import Video
from unirl.types.reward import RewardRequest

from ._batch import batch_resample_mono, deduplicate_prompts
from .base import LocalRewardBackend

_IMAGEBIND_LICENSE_WARNING = (
    "ImageBind is licensed under CC-BY-NC-SA 4.0 (NonCommercial). Using it in "
    "commercial applications may violate the license. "
    "See https://github.com/facebookresearch/ImageBind/blob/main/LICENSE"
)
_IMAGEBIND_INSTALL_MSG = (
    "ImageBind is not installed. Install with:\n"
    "  pip install git+https://github.com/facebookresearch/ImageBind.git\n"
    "  pip install git+https://github.com/facebookresearch/pytorchvideo.git\n"
    "Note: ImageBind is CC-BY-NC-SA 4.0 (NonCommercial only)."
)

_IB_AUDIO_SAMPLE_RATE = 16_000
_IB_AUDIO_NUM_MEL_BINS = 128
_IB_AUDIO_TARGET_LENGTH = 204
_IB_AUDIO_CLIP_DURATION = 2
_IB_AUDIO_CLIPS_PER_SAMPLE = 3
_IB_AUDIO_MEAN = -4.268
_IB_AUDIO_STD = 9.138

_IB_VISION_SIZE = 224
_IB_VISION_MEAN = (0.48145466, 0.4578275, 0.40821073)
_IB_VISION_STD = (0.26862954, 0.26130258, 0.27577711)

_IMAGEBIND_MODES = ("audio_video", "text_audio", "text_video", "all")
_IMAGEBIND_DEFAULT_WEIGHTS = {"audio_video": 0.5, "text_audio": 0.25, "text_video": 0.25}


class ImageBindRewardScorer(LocalRewardBackend):
    """Audio-video / audio-text alignment reward using Meta ImageBind."""

    canonical_model_name = "imagebind"
    input_kind = "video"

    def __init__(self, *, config: "ImageBindSpec", base_device: str) -> None:
        self._mode = config.mode
        if self._mode not in _IMAGEBIND_MODES:
            raise ValueError(f"ImageBindSpec.mode must be one of {_IMAGEBIND_MODES}; got {config.mode!r}.")
        self._weights = dict(_IMAGEBIND_DEFAULT_WEIGHTS if config.weights is None else config.weights)
        if self._mode == "all":
            if set(self._weights) != set(_IMAGEBIND_DEFAULT_WEIGHTS):
                raise ValueError(
                    f"ImageBindSpec.weights must contain exactly {sorted(_IMAGEBIND_DEFAULT_WEIGHTS)} "
                    f"for mode='all'; got {sorted(self._weights)}."
                )
            if any(
                not isinstance(weight, (int, float)) or not math.isfinite(weight) for weight in self._weights.values()
            ):
                raise ValueError("ImageBindSpec.weights values must be finite numbers.")
            self._weights = {name: float(weight) for name, weight in self._weights.items()}
        super().__init__(
            device=resolve_device(config.device, base_device),
            batch_size=config.batch_size,
            prompt_source=config.prompt_source,
        )

    def covers_prompt_video(self) -> bool:
        return self._mode == "text_video" or (self._mode == "all" and self._weights["text_video"] > 0.0)

    def _load_model(self) -> None:
        warnings.warn(_IMAGEBIND_LICENSE_WARNING, stacklevel=2)
        try:
            from imagebind.models import imagebind_model
        except ImportError as e:
            raise ImportError(_IMAGEBIND_INSTALL_MSG) from e

        self.model = imagebind_model.imagebind_huge(pretrained=True).to(self.device).eval()

    def _preprocess_audio_to_melspec(self, audio_list: List[torch.Tensor], src_sample_rate: int) -> torch.Tensor:
        import torchaudio.compliance.kaldi as kaldi

        mono_waveforms = batch_resample_mono(audio_list, src_sample_rate, _IB_AUDIO_SAMPLE_RATE)
        batch_clips = []
        samples_per_clip = _IB_AUDIO_CLIP_DURATION * _IB_AUDIO_SAMPLE_RATE
        for wf_1d in mono_waveforms:
            wf = wf_1d.unsqueeze(0)
            duration_s = wf.shape[1] / _IB_AUDIO_SAMPLE_RATE
            if duration_s <= _IB_AUDIO_CLIP_DURATION:
                clip_starts = [0.0] * _IB_AUDIO_CLIPS_PER_SAMPLE
            else:
                spacing = (duration_s - _IB_AUDIO_CLIP_DURATION) / max(_IB_AUDIO_CLIPS_PER_SAMPLE - 1, 1)
                clip_starts = [i * spacing for i in range(_IB_AUDIO_CLIPS_PER_SAMPLE)]

            mel_clips = []
            for start_s in clip_starts:
                start_idx = int(start_s * _IB_AUDIO_SAMPLE_RATE)
                clip = wf[:, start_idx : start_idx + samples_per_clip]
                if clip.shape[1] < samples_per_clip:
                    clip = F.pad(clip, (0, samples_per_clip - clip.shape[1]))
                clip = clip - clip.mean()
                fbank = kaldi.fbank(
                    clip,
                    htk_compat=True,
                    sample_frequency=_IB_AUDIO_SAMPLE_RATE,
                    use_energy=False,
                    window_type="hanning",
                    num_mel_bins=_IB_AUDIO_NUM_MEL_BINS,
                    dither=0.0,
                    frame_length=25,
                    frame_shift=10,
                ).transpose(0, 1)
                n_frames = fbank.shape[1]
                if n_frames < _IB_AUDIO_TARGET_LENGTH:
                    fbank = F.pad(fbank, (0, _IB_AUDIO_TARGET_LENGTH - n_frames))
                else:
                    fbank = fbank[:, :_IB_AUDIO_TARGET_LENGTH]
                mel = (fbank.unsqueeze(0) - _IB_AUDIO_MEAN) / _IB_AUDIO_STD
                mel_clips.append(mel)
            batch_clips.append(torch.stack(mel_clips, dim=0))
        return torch.stack(batch_clips, dim=0).to(device=self.device, non_blocking=True)

    def _preprocess_video(self, video_list: List[Video]) -> torch.Tensor:
        batch_result = []
        num_clips = 5
        frames_per_clip = 2
        mean = torch.tensor(_IB_VISION_MEAN, dtype=torch.float32, device=self.device).view(1, 3, 1, 1, 1)
        std = torch.tensor(_IB_VISION_STD, dtype=torch.float32, device=self.device).view(1, 3, 1, 1, 1)
        for video in video_list:
            frames = video.frames  # [T, C, H, W]
            T = int(frames.shape[0])
            clip_indices = torch.stack(
                [
                    torch.linspace(
                        max(0, int((i + 0.5) * T / num_clips) - frames_per_clip // 2),
                        min(T - 1, int((i + 0.5) * T / num_clips) + frames_per_clip // 2 - 1),
                        frames_per_clip,
                        device=frames.device,
                    ).long()
                    for i in range(num_clips)
                ],
                dim=0,
            )
            selected = (
                frames.index_select(0, clip_indices.reshape(-1)).detach().to(device=self.device, non_blocking=True)
            )
            selected = selected.float().div_(255.0) if not selected.is_floating_point() else selected.float()
            C, H, W = int(selected.shape[1]), int(selected.shape[2]), int(selected.shape[3])
            clips = selected.reshape(num_clips, frames_per_clip, C, H, W).permute(0, 2, 1, 3, 4).contiguous()
            if W <= H:
                new_w, new_h = _IB_VISION_SIZE, int(H / W * _IB_VISION_SIZE)
            else:
                new_w, new_h = int(W / H * _IB_VISION_SIZE), _IB_VISION_SIZE
            clips = F.interpolate(
                clips.reshape(num_clips * C * frames_per_clip, 1, H, W),
                size=(new_h, new_w),
                mode="bilinear",
                align_corners=False,
            ).reshape(num_clips, C, frames_per_clip, new_h, new_w)
            clips = (clips - mean) / std
            all_crops = []
            for i in range(num_clips):
                clip = clips[i]
                if new_h > new_w:
                    for y in (0, (new_h - _IB_VISION_SIZE) // 2, new_h - _IB_VISION_SIZE):
                        all_crops.append(clip[:, :, y : y + _IB_VISION_SIZE, :])
                else:
                    for x in (0, (new_w - _IB_VISION_SIZE) // 2, new_w - _IB_VISION_SIZE):
                        all_crops.append(clip[:, :, :, x : x + _IB_VISION_SIZE])
            batch_result.append(torch.stack(all_crops, dim=0))
        return torch.stack(batch_result, dim=0)

    def _compute_model_rewards(self, request: RewardRequest) -> List[float]:
        from imagebind.data import load_and_transform_text
        from imagebind.models.imagebind_model import ModalityType

        audio = request.audio
        videos_prim = request.generated.get("video")
        videos = None if videos_prim is None else videos_prim.to_list()
        prompts = self.prompts(request)

        need_text = self._mode in ("text_audio", "text_video", "all")
        need_audio = self._mode in ("audio_video", "text_audio", "all")
        need_video = self._mode in ("audio_video", "text_video", "all")

        if need_audio and audio is None:
            raise ValueError("ImageBindRewardScorer: mode needs audio but request.generated['audio'] is None.")
        if need_video and videos is None:
            raise ValueError("ImageBindRewardScorer: mode needs video but request.generated['video'] is None.")

        if need_audio and need_video and len(audio) != len(videos):
            raise ValueError(
                f"ImageBindRewardScorer expected equal audio/video counts, got audio={len(audio)} video={len(videos)}."
            )
        n = len(audio) if need_audio else len(videos)
        if n == 0:
            return []
        if need_text and len(prompts) != n:
            raise ValueError(f"ImageBindRewardScorer expected {n} prompts for mode={self._mode!r}, got {len(prompts)}.")

        src_rate = int(request.audio_sample_rate) if request.audio_sample_rate is not None else _IB_AUDIO_SAMPLE_RATE

        def cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return (F.normalize(a.float(), dim=-1) * F.normalize(b.float(), dim=-1)).sum(dim=-1)

        with torch.no_grad():
            text_embs_all: Optional[torch.Tensor] = None
            if need_text:
                unique_prompts, inverse = deduplicate_prompts(prompts)
                text_parts: List[torch.Tensor] = []
                for i in range(0, len(unique_prompts), self.batch_size):
                    toks = load_and_transform_text(unique_prompts[i : i + self.batch_size], self.device)
                    text_parts.append(self.model({ModalityType.TEXT: toks})[ModalityType.TEXT].float())
                unique_text_embs = torch.cat(text_parts, dim=0)
                idx = torch.tensor(inverse, dtype=torch.long, device=unique_text_embs.device)
                text_embs_all = unique_text_embs.index_select(0, idx)

            reward_parts: List[torch.Tensor] = []
            for start in range(0, n, self.batch_size):
                end = min(start + self.batch_size, n)
                inputs: Dict[str, torch.Tensor] = {}
                if need_audio:
                    inputs[ModalityType.AUDIO] = self._preprocess_audio_to_melspec(audio[start:end], src_rate)
                if need_video:
                    inputs[ModalityType.VISION] = self._preprocess_video(videos[start:end])
                embeddings = self.model(inputs)

                if self._mode == "audio_video":
                    chunk_rewards = cos(embeddings[ModalityType.AUDIO], embeddings[ModalityType.VISION])
                elif self._mode == "text_audio":
                    chunk_rewards = cos(text_embs_all[start:end], embeddings[ModalityType.AUDIO])
                elif self._mode == "text_video":
                    chunk_rewards = cos(text_embs_all[start:end], embeddings[ModalityType.VISION])
                else:
                    w = self._weights
                    av = cos(embeddings[ModalityType.AUDIO], embeddings[ModalityType.VISION])
                    ta = cos(text_embs_all[start:end], embeddings[ModalityType.AUDIO])
                    tv = cos(text_embs_all[start:end], embeddings[ModalityType.VISION])
                    chunk_rewards = w["audio_video"] * av + w["text_audio"] * ta + w["text_video"] * tv
                reward_parts.append(chunk_rewards)

        return torch.cat(reward_parts, dim=0).float().cpu().tolist()


@dataclass
class ImageBindSpec(PromptRewardComponentSpec):
    """Typed config for the ImageBind audio-video reward component (NonCommercial)."""

    batch_size: int = 8
    device: str = "auto"
    mode: str = "audio_video"
    weights: Optional[Dict[str, float]] = None
