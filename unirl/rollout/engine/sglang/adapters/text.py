"""``TextLMAdapter`` — the per-shape base adapter for a packed-text generation Part."""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import torch

from unirl.config.require import require
from unirl.rollout.engine.sglang.adapters.base import (
    ModelAdapter,
    PreparedInputs,
    register_adapter,
)
from unirl.rollout.engine.sglang.backends import RawResult
from unirl.rollout.engine.sglang.utils import (
    ResolvedSampling,
    build_text_conversations,
    pack_prompt_condition,
)
from unirl.rollout.engine.sglang.utils.sampling import derive_sampling_seed
from unirl.types.primitives import Texts
from unirl.types.sample import Sample
from unirl.types.segments.base import SegmentStatus
from unirl.types.segments.text import TextSegment

logger = logging.getLogger(__name__)

_FINISH_TO_STATUS = {
    "stop": SegmentStatus.COMPLETED,
    "length": SegmentStatus.TRUNCATED,
    "abort": SegmentStatus.ABORTED,
}


@register_adapter("text")
class TextLMAdapter(ModelAdapter):
    """Text-only LLM conversion (e.g. Qwen3). The base the VLM adapter derives."""

    def validate(self) -> None:
        super().validate()
        forbidden_tokens = getattr(self.cfg, "response_forbidden_tokens", None)
        self._response_forbidden_token_ids: Tuple[int, ...] = ()
        if forbidden_tokens is not None and len(forbidden_tokens):
            vocab = self._tokenizer.get_vocab()
            unknown = [token for token in forbidden_tokens if token not in vocab]
            require(
                not unknown,
                f"{type(self).__name__}: response_forbidden_tokens are absent from the tokenizer vocabulary: {unknown}",
            )
            self._response_forbidden_token_ids = tuple(dict.fromkeys(int(vocab[token]) for token in forbidden_tokens))
        if not self._has_chat_template():
            logger.info(
                "%s: tokenizer has no chat template — raw-text completion rollouts",
                type(self).__name__,
            )

    def _has_chat_template(self) -> bool:
        return hasattr(self._tokenizer, "apply_chat_template") and bool(getattr(self._tokenizer, "chat_template", None))

    def build_inputs(self, sample: Sample, *, sampling: ResolvedSampling) -> PreparedInputs:
        use_template = self._has_chat_template()
        require(
            use_template or sampling.system_instruction is None,
            f"{type(self).__name__}: system_instruction is configured but the tokenizer "
            "has no chat template to render it (raw-text completion mode)",
        )

        wire: List[Dict[str, Any]] = []
        prompt_token_ids: List[List[int]] = []

        if use_template:
            conversations, k = build_text_conversations(sample, sampling.system_instruction)
            require(
                k == sampling.fanout,
                f"{type(self).__name__}.build_inputs: de-expanded fan-out k={k} != "
                f"resolved fanout={sampling.fanout}; conversation grouping and the sampling block "
                "disagree on the gen branch.",
            )
            if sampling.base_seed is not None:
                conversations = [messages for messages in conversations for _ in range(k)]
            sample_ids = self._wire_seed_identities(sample, sampling, expected=len(conversations))
            for messages, sample_id in zip(conversations, sample_ids):
                payload = self.base_payload(sampling, sample_id=sample_id)
                ids = self.apply_chat_template(messages)
                payload["input_ids"] = ids
                prompt_token_ids.append(list(ids))
                wire.append(payload)
        else:
            prompts = self.extract_prompts(sample)
            if sampling.base_seed is not None:
                prompts = [prompt for prompt in prompts for _ in range(sampling.fanout)]
            sample_ids = self._wire_seed_identities(sample, sampling, expected=len(prompts))
            for prompt, sample_id in zip(prompts, sample_ids):
                payload = self.base_payload(sampling, sample_id=sample_id)
                payload["text"] = prompt
                ids = list(self._tokenizer.encode(prompt))
                prompt_token_ids.append(ids)
                wire.append(payload)

        return PreparedInputs(
            wire=wire,
            prompt_token_ids=prompt_token_ids,
            resolved_n=sampling.n,
        )

    def extract_prompts(self, sample: Sample) -> List[str]:
        text_primitive = sample.parts[0].primitives.get("text")
        require(
            text_primitive is not None and isinstance(text_primitive, Texts),
            f"{type(self).__name__} requires the input Part.primitives['text']: Texts",
        )
        return list(text_primitive.texts)

    @staticmethod
    def _wire_seed_identities(
        sample: Sample,
        sampling: ResolvedSampling,
        *,
        expected: int,
    ) -> List[Optional[str]]:
        """Return sample IDs aligned to wire requests, or ``None`` when no wire seed is needed."""
        if sampling.base_seed is None:
            return [None] * expected

        identities = sample.parts[-1].sample_ids
        require(
            len(identities) == expected,
            "SGLang per-request seed derivation requires one stable sample_id per wire request; "
            f"got {len(identities)} ids for {expected} requests",
        )
        return identities

    def base_payload(
        self,
        sampling: ResolvedSampling,
        *,
        sample_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """The sampling fields every ``/generate`` payload carries."""
        block = dict(sampling.block)
        if sampling.logprob_top_k > 0 and self.model_family == "qwen3_5_text":
            require(block.get("temperature") == 1.0, "Qwen3.5 score centering requires temperature=1")
        if self._response_forbidden_token_ids:
            require(
                sampling.logprob_top_k == 0 or self.model_family == "qwen3_5_text",
                "score centering does not support response_forbidden_tokens: replay does not apply logit bias",
            )
            logit_bias = dict(block.get("logit_bias") or {})
            for token_id in self._response_forbidden_token_ids:
                logit_bias[str(token_id)] = -1.0e9
            block["logit_bias"] = logit_bias
        payload = {
            "sampling_params": block,
            "return_logprob": sampling.return_logprob,
        }
        if sampling.logprob_top_k > 0:
            payload["top_logprobs_num"] = sampling.logprob_top_k
        if sampling.base_seed is not None:
            require(sample_id is not None, "SGLang per-request seed derivation requires a stable sample_id")
            payload["sampling_params"]["sampling_seed"] = derive_sampling_seed(sampling.base_seed, sample_id)
        return payload

    def apply_chat_template(self, messages: List[Dict[str, Any]]) -> List[int]:
        """Tokenize a chat conversation into ``input_ids`` via the chat template."""
        template_kwargs: Dict[str, Any] = {
            "add_generation_prompt": True,
            "tokenize": True,
            "return_dict": False,
        }
        template_kwargs.update(self.cfg.chat_template_kwargs)
        ids = self._tokenizer.apply_chat_template(messages, **template_kwargs)
        if hasattr(ids, "input_ids"):  # BatchEncoding (return_dict re-enabled)
            ids = ids["input_ids"]
        if hasattr(ids, "tolist"):  # torch / numpy tensor (return_tensors)
            ids = ids.tolist()
        if ids and isinstance(ids[0], (list, tuple)):  # leading batch dim of 1
            ids = ids[0]
        return [int(t) for t in ids]

    def build_response(self, sample: Sample, prepared: PreparedInputs, raw: List[RawResult]) -> Sample:
        """Fill the frontier gen ``Part`` from the seam's per-candidate results."""
        gen_part = sample.parts[-1]
        n = prepared.resolved_n
        n_prompts = len(prepared.prompt_token_ids)
        require(
            len(raw) == n_prompts * n,
            f"{type(self).__name__}.build_response: expected {n_prompts * n} "
            f"candidates ({n_prompts} prompts × n={n}); got {len(raw)}",
        )
        require(
            len(gen_part.sample_ids) == len(raw),
            f"{type(self).__name__}.build_response: gen shell holds "
            f"{len(gen_part.sample_ids)} samples but the seam returned {len(raw)}",
        )

        filled = gen_part.fill(
            segment=self.build_segment(sample, prepared, raw),
            primitives={"text": self.build_decoded(sample, prepared, raw)},
            conditions=self.build_conditions(sample, prepared, raw),
            status=self.build_status(raw),
        )
        return Sample(parts=[*sample.parts[:-1], filled])

    def build_segment(self, sample: Sample, prepared: PreparedInputs, raw: List[RawResult]) -> TextSegment:
        """Pack the per-candidate tokens/logprobs, each row pointing at its own slot."""
        widths = {int(p.get("top_logprobs_num", p.get("logprob_top_k", 0))) for p in prepared.wire}
        require(len(widths) <= 1, "center candidate widths must match across requests")
        width = next(iter(widths), 0)
        if width > 0:
            ids_rows, logp_rows = [], []
            for r in raw:
                require(len(r.logprobs) == len(r.token_ids), "sampled log-probs must align with token_ids")
                if self.model_family == "qwen3_5_text":
                    require(
                        all(token not in self._response_forbidden_token_ids for token in r.token_ids),
                        "Qwen3.5 rollout sampled a forbidden placeholder token",
                    )
                ids = r.center_ids if r.center_ids is not None else []
                logps = r.center_log_probs if r.center_log_probs is not None else []
                require(
                    len(ids) == len(logps) == len(r.token_ids),
                    "center candidate rows must align with token_ids",
                )
                for id_row, logp_row in zip(ids, logps, strict=True):
                    require(len(id_row) == len(logp_row) <= width, "invalid center candidate width")
                    require(any(math.isfinite(lp) for lp in logp_row), "center candidate row has no finite log-probs")
                    if self.model_family == "qwen3_5_text":
                        require(
                            all(
                                token not in self._response_forbidden_token_ids or not math.isfinite(lp)
                                for token, lp in zip(id_row, logp_row, strict=True)
                            ),
                            "Qwen3.5 center candidates contain a finite forbidden-token log-prob",
                        )
                ids_rows.append(
                    torch.tensor([row + [0] * (width - len(row)) for row in ids], dtype=torch.long).reshape(-1, width)
                )
                logp_rows.append(
                    torch.tensor(
                        [row + [float("-inf")] * (width - len(row)) for row in logps], dtype=torch.float32
                    ).reshape(-1, width)
                )
            return TextSegment.pack(
                tokens=[torch.tensor(r.token_ids, dtype=torch.long) for r in raw],
                log_probs=[torch.tensor(r.logprobs, dtype=torch.float32) for r in raw],
                center_ids=ids_rows,
                center_log_probs=logp_rows,
            )
        if raw and getattr(raw[0], "center_ids", None) is not None:
            for r in raw:
                require(
                    r.center_ids is not None and r.center_log_probs is not None,
                    f"{type(self).__name__}.build_segment: center_ids/center_log_probs must be present on every candidate",
                )
                require(
                    len(r.center_ids) == len(r.token_ids) and len(r.center_log_probs) == len(r.token_ids),
                    f"{type(self).__name__}.build_segment: center rows must align with token_ids",
                )
            return TextSegment.pack(
                tokens=[torch.tensor(r.token_ids, dtype=torch.long) for r in raw],
                log_probs=[torch.tensor(r.logprobs, dtype=torch.float32) for r in raw],
                center_ids=[torch.tensor(r.center_ids, dtype=torch.long) for r in raw],
                center_log_probs=[torch.tensor(r.center_log_probs, dtype=torch.float32) for r in raw],
            )
        return TextSegment.pack(
            tokens=[torch.tensor(r.token_ids, dtype=torch.long) for r in raw],
            log_probs=[torch.tensor(r.logprobs, dtype=torch.float32) for r in raw],
        )

    @staticmethod
    def build_status(raw: List[RawResult]) -> torch.Tensor:
        """Per-candidate terminal status from the seam's ``finish_reason``, as a ``[n_candidates]`` long tensor."""
        return torch.tensor(
            [_FINISH_TO_STATUS.get(r.finish_reason, SegmentStatus.PENDING) for r in raw],
            dtype=torch.long,
        )

    def build_decoded(self, sample: Sample, prepared: PreparedInputs, raw: List[RawResult]) -> Texts:
        """Emit the RAW sampler text per candidate (verl-reference parity)."""
        return Texts(texts=[r.text for r in raw])

    def build_conditions(self, sample: Sample, prepared: PreparedInputs, raw: List[RawResult]) -> Dict[str, Any]:
        """The replay conditions — the prompt ids the server saw, per sample."""
        per_sample, _ = self.replicate_per_sample(prepared)
        conditions: Dict[str, Any] = {}
        prompt_condition = pack_prompt_condition(per_sample, pad_token_id=self.pad_token_id())
        if prompt_condition is not None:
            conditions["prompt"] = prompt_condition
        return conditions

    @staticmethod
    def replicate_per_sample(prepared: PreparedInputs) -> Tuple[List[List[int]], List[int]]:
        """Replicate per-prompt values to per-sample rows (prompt-major order)."""
        n = prepared.resolved_n
        per_sample: List[List[int]] = []
        prompt_index: List[int] = []
        for i, ids in enumerate(prepared.prompt_token_ids):
            for _ in range(n):
                per_sample.append(list(ids))
                prompt_index.append(i)
        return per_sample, prompt_index


@register_adapter("qwen3_5_text")
class Qwen3_5TextAdapter(TextLMAdapter):
    """Text adapter with Qwen3.5 placeholder masking."""

    def validate(self) -> None:
        super().validate()
        require(
            set(self.cfg.response_forbidden_tokens or ()) == {"<|image_pad|>", "<|video_pad|>"},
            "qwen3_5_text requires exactly the image and video placeholder tokens to be forbidden",
        )
        require(self.cfg.image_token is None, "qwen3_5_text supports text-only rollouts")


__all__ = ["TextLMAdapter", "Qwen3_5TextAdapter"]
