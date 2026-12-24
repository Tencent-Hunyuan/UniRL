"""CLAP audio-text alignment reward — LAION CLAP via HuggingFace transformers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import torch
import torch.nn.functional as F

from unirl.reward.base import PromptRewardComponentSpec
from unirl.reward.local.device import resolve_device
from unirl.types.reward import RewardRequest

from ._batch import batch_resample_mono, deduplicate_prompts, extract_feature_tensor
from .base import LocalRewardBackend


class CLAPRewardScorer(LocalRewardBackend):
    """Audio-text alignment reward using LAION CLAP."""

    canonical_model_name = "clap"
    input_kind = "video"
    CLAP_SAMPLE_RATE = 48_000

    def __init__(self, *, config: "CLAPSpec", base_device: str) -> None:
        super().__init__(
            device=resolve_device(config.device, base_device),
            batch_size=config.batch_size,
            prompt_source=config.prompt_source,
            model_id=config.model_id,
        )

    def _load_model(self) -> None:
        from transformers import ClapModel, ClapProcessor

        model_id = self.model_kwargs["model_id"]
        self.model = ClapModel.from_pretrained(model_id).to(device=self.device, dtype=torch.float32).eval()
        self.processor = ClapProcessor.from_pretrained(model_id)

    def _encode_unique_prompts(self, prompts: Sequence[str]) -> torch.Tensor:
        """Encode deduplicated text prompts in ``self.batch_size`` chunks."""
        unique_prompts, inverse = deduplicate_prompts(prompts)
        parts: List[torch.Tensor] = []
        for i in range(0, len(unique_prompts), self.batch_size):
            text_inputs = self.processor.tokenizer(
                unique_prompts[i : i + self.batch_size],
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            text_inputs = {k: v.to(device=self.device, non_blocking=True) for k, v in text_inputs.items()}
            emb = extract_feature_tensor(self.model.get_text_features(**text_inputs)).float()
            parts.append(F.normalize(emb, p=2, dim=-1))
        unique_embs = torch.cat(parts, dim=0)
        idx = torch.tensor(inverse, dtype=torch.long, device=unique_embs.device)
        return unique_embs.index_select(0, idx)

    def _compute_model_rewards(self, request: RewardRequest) -> List[float]:
        audio = request.audio
        prompts = self.prompts(request)
        if audio is None:
            raise ValueError(
                "CLAPRewardScorer requires audio in the reward request "
                "(request.generated['audio']); got none. Ensure the pipeline "
                "decodes audio into Part.primitives['audio'] for LTX-2.3 T2AV."
            )
        if request.audio_sample_rate is None:
            raise ValueError("CLAPRewardScorer requires request.audio_sample_rate (source Hz); got None.")
        if len(audio) != len(prompts):
            raise ValueError(
                f"CLAPRewardScorer expected equal audio/prompt counts, got audio={len(audio)} prompts={len(prompts)}."
            )
        if not audio:
            return []

        src_rate = int(request.audio_sample_rate)
        feature_extractor = self.processor.feature_extractor
        max_samples = int(feature_extractor.nb_max_samples)
        hop_length = int(getattr(feature_extractor, "hop_length", 0))
        max_frames = (max_samples // hop_length) if hop_length > 0 else max_samples

        with torch.no_grad():
            text_embeds = self._encode_unique_prompts(prompts)
            audio_parts: List[torch.Tensor] = []
            for i in range(0, len(audio), self.batch_size):
                waveforms_np = [
                    wf.numpy()
                    for wf in batch_resample_mono(audio[i : i + self.batch_size], src_rate, self.CLAP_SAMPLE_RATE)
                ]
                audio_inputs = feature_extractor(
                    waveforms_np,
                    sampling_rate=self.CLAP_SAMPLE_RATE,
                    return_tensors="pt",
                    padding=True,
                )
                audio_inputs = {k: v.to(device=self.device, non_blocking=True) for k, v in audio_inputs.items()}
                # Override HF ClapFeatureExtractor's training-only random is_longer flip (see unirl/reward/README.md).
                all_short = (
                    all(len(wf) // hop_length <= max_frames for wf in waveforms_np)
                    if hop_length > 0
                    else all(len(wf) <= max_samples for wf in waveforms_np)
                )
                if "is_longer" in audio_inputs and all_short:
                    audio_inputs["is_longer"] = torch.zeros_like(audio_inputs["is_longer"])
                emb = extract_feature_tensor(self.model.get_audio_features(**audio_inputs)).float()
                audio_parts.append(F.normalize(emb, p=2, dim=-1))

            audio_embeds = torch.cat(audio_parts, dim=0)
            scores = (audio_embeds * text_embeds).sum(dim=-1)
        return scores.cpu().tolist()


@dataclass
class CLAPSpec(PromptRewardComponentSpec):
    """Typed config for the CLAP audio-text reward component."""

    batch_size: int = 8
    device: str = "auto"
    model_id: str = "laion/larger_clap_general"
