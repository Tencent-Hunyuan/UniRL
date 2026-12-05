"""PickScore v1 scorer.

Mirrors flow_grpo/pickscore_scorer.py: PickScore_v1 CLIP model with its
H-14 processor, loaded from the same directory (or HF id) as the model
weights. Scales scores by 1/26 (matching flow_grpo) to bring them
roughly into 0-1 range. Single sub-metric `pickscore`.

Follows the same "weights_path (local) else model_name (HF fallback)"
convention as clip.py: if weights_path is given, both the model and its
CLIPProcessor are loaded from that directory; otherwise both fall back
to model_name via HF hub. The PickScore_v1 HF repo (and any local mirror
of it) ships the CLIP processor files — preprocessor_config.json,
tokenizer.json, vocab.json, merges.txt — alongside the weights, so no
separate processor path is needed.
"""

from __future__ import annotations

import torch

from reward_service.scorers._common import resolve_dtype, resolve_model_path, score_clip_pairs, split_last_turn
from reward_service.scorers.base import BaseScorer, ScoreItem
from reward_service.scorers.registry import register


class PickScoreScorer(BaseScorer):
    name = "pickscore"
    sub_metric_names = ("pickscore",)

    def __init__(
        self,
        model_name: str = "yuvalkirstain/PickScore_v1",
        weights_path: str | None = None,
        dtype: str = "float32",
        device: str = "cuda",
    ) -> None:
        from transformers import CLIPModel, CLIPProcessor

        torch_dtype = resolve_dtype(dtype)
        path = resolve_model_path(model_name, weights_path)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(path).to(self.device, dtype=torch_dtype).eval()
        self.model.requires_grad_(False)
        self.processor = CLIPProcessor.from_pretrained(path)

    @torch.inference_mode()
    def score(self, items: list[ScoreItem]) -> list[dict[str, float]]:
        if not items:
            return []
        prompts, images = split_last_turn(items)
        scores = score_clip_pairs(self.model, self.processor, prompts, images, self.device, scale_divisor=26.0)
        return [{"pickscore": s} for s in scores]


register("pickscore", PickScoreScorer)
