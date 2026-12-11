"""GenEval2 Soft-TIFA reward scorer."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image

from unirl.reward.base import PromptRewardComponentSpec
from unirl.reward.local.device import resolve_device
from unirl.types.reward import RewardRequest

from .base import LocalRewardBackend

_WORD_TO_DIGIT = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}

_YES_SURFACE_FORMS = ("Yes", "yes", " Yes", " yes")


def _answer_surface_forms(question: str, expected: str) -> tuple[str, ...]:
    """Surface forms of the expected answer to score at the first token."""
    expected = ("" if expected is None else str(expected)).strip()
    if question.startswith("How many"):
        forms = [expected, expected.capitalize(), " " + expected, " " + expected.capitalize()]
        digit = _WORD_TO_DIGIT.get(expected.lower())
        if digit is not None:
            forms += [digit, " " + digit]
        return tuple(forms)

    if expected.lower() != "yes":
        raise ValueError(f"GenEval2 non-counting atom expects 'Yes', got {expected!r} for question {question!r}")
    return _YES_SURFACE_FORMS


class GenEval2RewardScorer(LocalRewardBackend):
    """GenEval2 Soft-TIFA compositional reward using Qwen3-VL VQA."""

    canonical_model_name = "geneval2"

    def __init__(self, *, config: "GenEval2Spec", base_device: str) -> None:
        self._model_name_or_path = config.model_name
        self._aggregation = config.aggregation.lower()
        self._data_path = config.data_path
        if self._aggregation not in ("am", "gm"):
            raise ValueError(f"aggregation must be 'am' or 'gm', got {self._aggregation!r}")

        super().__init__(
            device=resolve_device(config.device, base_device),
            batch_size=config.batch_size,
            prompt_source=config.prompt_source,
        )
        self._answer_token_cache: Dict[Tuple[str, str], List[int]] = {}

    def _load_model(self) -> None:
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(self._model_name_or_path)
        self.processor.tokenizer.padding_side = "right"
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(self._model_name_or_path, torch_dtype="auto")
        self.model.to(self.device)
        self.model.eval()
        self._answer_token_cache.clear()

        self._prompt_to_vqa: Optional[Dict[str, List[Any]]] = None
        if self._data_path:
            p = Path(self._data_path).expanduser()
            if p.is_file():
                data_paths = [p]
            elif p.is_dir():
                data_paths = [p / name for name in ("train.jsonl", "test.jsonl") if (p / name).is_file()]
            else:
                data_paths = []
            if data_paths:
                out: Dict[str, List[Any]] = {}
                for path in data_paths:
                    with path.open(encoding="utf-8") as f:
                        for line in f:
                            line = line.strip()
                            if not line:
                                continue
                            obj = json.loads(line)
                            prompt = obj.get("prompt")
                            vqa = obj.get("vqa_list")
                            if prompt is not None and vqa is not None:
                                out[prompt] = vqa
                self._prompt_to_vqa = out

    def _resolve_answer_token_ids(self, question: str, answer: str) -> List[int]:
        """Resolve and cache first-token IDs for the expected answer surface forms."""
        key = (question, "" if answer is None else str(answer))
        cached = self._answer_token_cache.get(key)
        if cached is not None:
            return cached
        token_ids: List[int] = []
        for form in _answer_surface_forms(question, answer):
            encoded = self.processor.tokenizer.encode(form)
            if encoded:
                token_ids.append(encoded[0])
        if len(self._answer_token_cache) >= 4096:
            self._answer_token_cache.clear()
        self._answer_token_cache[key] = token_ids
        return token_ids

    def _aggregate_atom_scores(self, score_list: List[float]) -> float:
        """Aggregate per-atom VQA probabilities via geometric or arithmetic mean."""
        if not score_list:
            return 0.0
        if self._aggregation == "gm":
            return float(math.exp(sum(math.log(max(x, 1e-300)) for x in score_list) / len(score_list)))
        return sum(score_list) / len(score_list)

    def _compute_model_rewards(self, request: RewardRequest) -> List[float]:
        images = request.images
        prompts = self.prompts(request)
        if images is None:
            raise ValueError("GenEval2RewardScorer requires generated images in RewardRequest.generated['image']")
        if len(images) != len(prompts):
            raise ValueError(
                f"GenEval2RewardScorer expected equal image/prompt counts, "
                f"got images={len(images)} prompts={len(prompts)}"
            )

        atoms: List[Tuple[int, Image.Image, str, List[int]]] = []
        for i in range(len(prompts)):
            vqa_list = None
            if request.metadata and i < len(request.metadata) and request.metadata[i]:
                vqa_list = request.metadata[i].get("vqa_list")
            if vqa_list is None and self._prompt_to_vqa is not None:
                vqa_list = self._prompt_to_vqa.get(prompts[i])
            if not vqa_list:
                continue
            for vqa in vqa_list:
                question, answer = vqa[0], vqa[1]
                token_ids = self._resolve_answer_token_ids(question, answer)
                if token_ids:
                    atoms.append((i, images[i], question, token_ids))

        per_sample_scores: List[List[float]] = [[] for _ in range(len(prompts))]
        chunk_score_tensors: List[torch.Tensor] = []
        atom_sample_indices: List[int] = []
        self.processor.tokenizer.padding_side = "right"
        for start in range(0, len(atoms), self.batch_size):
            chunk = atoms[start : start + self.batch_size]
            messages_batch = [
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": img},
                            {"type": "text", "text": f"{question} Answer in one word."},
                        ],
                    }
                ]
                for _, img, question, _ in chunk
            ]
            template_input: Any = messages_batch[0] if len(messages_batch) == 1 else messages_batch
            template_kwargs: Dict[str, Any] = {
                "tokenize": True,
                "add_generation_prompt": True,
                "return_dict": True,
                "return_tensors": "pt",
            }
            if len(messages_batch) > 1:
                template_kwargs["padding"] = True
            inputs = self.processor.apply_chat_template(template_input, **template_kwargs).to(self.device)

            with torch.inference_mode():
                hidden = self.model.model(**inputs, use_cache=False).last_hidden_state
                attention_mask = inputs.get("attention_mask")
                if attention_mask is not None:
                    last_idx = attention_mask.sum(dim=1) - 1
                    last_hidden = hidden[torch.arange(len(chunk), device=hidden.device), last_idx]
                else:
                    last_hidden = hidden[:, -1, :]
                last_logits = self.model.lm_head(last_hidden)
                probs = F.softmax(last_logits.float(), dim=-1)
                max_forms = max(len(tids) for _, _, _, tids in chunk)
                padded_ids = torch.zeros((len(chunk), max_forms), dtype=torch.long)
                valid_mask = torch.zeros((len(chunk), max_forms), dtype=torch.float32)
                for row, (_, _, _, tids) in enumerate(chunk):
                    padded_ids[row, : len(tids)] = torch.tensor(tids, dtype=torch.long)
                    valid_mask[row, : len(tids)] = 1.0
                padded_ids = padded_ids.to(device=probs.device, non_blocking=True)
                valid_mask = valid_mask.to(device=probs.device, non_blocking=True)
                chunk_scores = (probs.gather(1, padded_ids) * valid_mask).sum(dim=1)
            chunk_score_tensors.append(chunk_scores)
            atom_sample_indices.extend(sample_idx for sample_idx, _, _, _ in chunk)

        if chunk_score_tensors:
            for sample_idx, score in zip(atom_sample_indices, torch.cat(chunk_score_tensors, dim=0).cpu().tolist()):
                per_sample_scores[sample_idx].append(float(score))

        return [self._aggregate_atom_scores(scores) for scores in per_sample_scores]


@dataclass
class GenEval2Spec(PromptRewardComponentSpec):
    """Typed config for the GenEval2 Soft-TIFA reward component."""

    batch_size: int = 1
    device: str = "auto"
    model_name: str = "Qwen/Qwen3-VL-8B-Instruct"
    data_path: str = ""
    aggregation: str = "gm"
