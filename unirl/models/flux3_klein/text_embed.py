"""Flux3KleinTextEmbedStage — Qwen3-VL chat-template text → TextEmbedCondition."""

from __future__ import annotations

import math
from collections import OrderedDict

import torch

from unirl.models.types.embedding import EmbedStage, dedup_prompts, embed_with_cpu_cache
from unirl.types.conditions import TextEmbedCondition
from unirl.types.primitives import Texts

from .bundle import Flux3KleinBundle

MAX_SEQUENCE_LENGTH = 8192
PAD_MULTIPLE = 80
HIDDEN_STATE_LAYERS = (4, 8, 12, 16, 20, 24, 28, 32)


class Flux3KleinTextEmbedStage(EmbedStage[Texts, TextEmbedCondition]):
    """Per-prompt Qwen3-VL windows; ``attn_mask`` marks each row's window, see README Gotchas."""

    def __init__(self, bundle: Flux3KleinBundle) -> None:
        self.bundle = bundle
        self._cache: OrderedDict[str, TextEmbedCondition] = OrderedDict()

    def embed(self, p: Texts) -> TextEmbedCondition:
        """Cache each prompt at its own window so no entry keeps another prompt's zero-padding."""
        uniq, inverse = dedup_prompts(p.texts)
        device = self.bundle.device
        conds = TextEmbedCondition.concat(
            [embed_with_cpu_cache([t], self._cache, lambda ts: self._encode_one(ts[0]), device=device) for t in uniq]
        )
        return conds if inverse is None else conds.select(inverse)

    @torch.no_grad()
    def _encode_one(self, prompt: str) -> TextEmbedCondition:
        """Mirror diffusers ``Flux3TextEncoderStep._get_qwen3_vl_prompt_embeds`` for one prompt."""
        text_encoder = self.bundle.text_encoder
        processor = self.bundle.processor
        device = self.bundle.device

        text = processor.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        tokenizer = processor.tokenizer
        real_length = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_SEQUENCE_LENGTH)[
            "input_ids"
        ].shape[1]
        window = min(math.ceil(real_length / PAD_MULTIPLE) * PAD_MULTIPLE, MAX_SEQUENCE_LENGTH)
        inputs = tokenizer(
            text, return_tensors="pt", padding="max_length", padding_side="right", truncation=True, max_length=window
        )
        input_ids = inputs["input_ids"].to(device)  # [1, window]
        attention_mask = inputs["attention_mask"].to(device)  # [1, window]
        position_ids = torch.arange(window, device=device)[None].masked_fill(attention_mask == 0, 1)

        output = text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            output_hidden_states=True,
            use_cache=False,
        )
        stacked = torch.stack([output.hidden_states[k] for k in HIDDEN_STATE_LAYERS], dim=1)  # [1, 8, window, 2560]
        embeds = stacked.to(dtype=text_encoder.dtype).permute(0, 2, 1, 3).flatten(2)  # [1, window, 20480]
        return TextEmbedCondition(embeds=embeds, attn_mask=torch.ones_like(attention_mask))


__all__ = ["Flux3KleinTextEmbedStage"]
