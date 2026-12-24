"""Autoregressive model interfaces."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator, List, Optional, Protocol, Tuple, TypeVar, runtime_checkable

import torch

from unirl.types.primitives import Texts
from unirl.types.sampling import ARSamplingParams
from unirl.types.segments import TextSegment

B = TypeVar("B")
C = TypeVar("C")
S = TypeVar("S")


def resolve_ar_stop_ids(sampling_params: ARSamplingParams, tokenizer: Any) -> List[int]:
    """Return deduplicated stop token IDs from ``sampling_params.stop_token_id`` and ``tokenizer.eos_token_id``."""
    ids: List[int] = []
    if sampling_params.stop_token_id is not None:
        ids.append(sampling_params.stop_token_id)
    eos = tokenizer.eos_token_id
    if eos is not None:
        if isinstance(eos, (list, tuple)):
            ids.extend(int(t) for t in eos)
        else:
            ids.append(int(eos))
    return list(dict.fromkeys(ids))


def pack_generated_text_segment(
    generated_tokens: List[List[int]],
    per_token_logps: List[List[float]],
    *,
    device: torch.device,
    center_ids: Optional[List[torch.Tensor]] = None,
    center_log_probs: Optional[List[torch.Tensor]] = None,
) -> TextSegment:
    """Pack per-sample token-id and log-prob lists into a varlen ``TextSegment``."""
    if (center_ids is None) != (center_log_probs is None):
        raise ValueError("pack_generated_text_segment: center_ids and center_log_probs must be given together")
    packed: dict[str, Any] = {}
    if center_ids is not None and center_log_probs is not None:
        packed = {"center_ids": center_ids, "center_log_probs": center_log_probs}
    return TextSegment.pack(
        tokens=[torch.tensor(toks, dtype=torch.long, device=device) for toks in generated_tokens],
        log_probs=[torch.tensor(lps, dtype=torch.float32, device=device) for lps in per_token_logps],
        **packed,
    )


def concat_optional_tensors(
    per_sample: Optional[List[Optional[torch.Tensor]]],
) -> Optional[torch.Tensor]:
    """Concatenate non-None per-sample tensors along dim 0, or return ``None`` if none are present."""
    if per_sample is None:
        return None
    parts = [t for t in per_sample if t is not None]
    return torch.cat(parts, dim=0) if parts else None


@runtime_checkable
class ARStage(Protocol[C]):
    """Rollout-level AR stage ``C → TextSegment``; ``replay`` returns packed varlen ``[total_tokens]``."""

    supports_center_replay: bool = False
    """True when ``replay(center_ids=...)`` returns train log-probs at those ids (score centering)."""

    def autoregress(
        self,
        conditions: C,
        *,
        sampling_params: ARSamplingParams,
        **kwargs: Any,
    ) -> TextSegment: ...

    def replay(
        self,
        conditions: C,
        *,
        segment: TextSegment,
        center_ids: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor: ...


@runtime_checkable
class ARStep(Protocol[B, C, S]):
    """Per-token AR kernel: ``sample(logits [B, vocab])`` to ``(token_id [B], log_prob [B])``, then a state advance."""

    def sample(self, logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]: ...

    def init_state(self, model: B, conditions: C, *, max_new_tokens: int) -> S: ...

    def step(self, model: B, conditions: C, state: S) -> Tuple[torch.Tensor, torch.Tensor, S]: ...


@contextmanager
def select_last_lm_head_row(lm_head: torch.nn.Module) -> Iterator[None]:
    """Project only the final hidden-state row for a scoped model forward."""

    def _select_hidden_states(_module: torch.nn.Module, args: Tuple[Any, ...]) -> Tuple[Any, ...]:
        if not args or not isinstance(args[0], torch.Tensor) or args[0].ndim != 3:
            raise ValueError("select_last_lm_head_row: expected lm_head input shape [B, L, H]")
        hidden_states = args[0]
        return (hidden_states[:, -1:, :], *args[1:])

    handle = lm_head.register_forward_pre_hook(_select_hidden_states)
    try:
        yield
    finally:
        handle.remove()


def left_pad_prompt(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    pad_id: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Re-pad a right-padded prompt batch to LEFT-padding for batched decode."""
    real_lens = attention_mask.long().sum(dim=1)
    if real_lens.numel() == 0:
        return input_ids, attention_mask
    max_real = int(real_lens.max().item())
    if max_real == 0:
        return input_ids, attention_mask

    batch = int(input_ids.shape[0])
    device = input_ids.device
    lp_ids = torch.full((batch, max_real), int(pad_id), dtype=input_ids.dtype, device=device)
    lp_mask = torch.zeros((batch, max_real), dtype=attention_mask.dtype, device=device)
    bool_mask = attention_mask.bool()
    for b in range(batch):
        n = int(real_lens[b].item())
        if n == 0:
            continue
        real_tokens = input_ids[b][bool_mask[b]][:max_real]
        lp_ids[b, max_real - n :] = real_tokens
        lp_mask[b, max_real - n :] = 1
    return lp_ids, lp_mask


def decode_text_segment(segment: TextSegment, tokenizer: Any) -> Texts:
    """Decode each per-sample varlen token chunk via ``tokenizer``."""
    if segment.tokens is None or segment.cu_seqlens is None:
        return Texts(texts=[])
    cu = [int(c) for c in segment.cu_seqlens.tolist()]
    out: List[str] = []
    for i in range(len(cu) - 1):
        chunk = segment.tokens[cu[i] : cu[i + 1]]
        ids = chunk.tolist() if chunk.numel() > 0 else []
        out.append(tokenizer.decode(ids, skip_special_tokens=True))
    return Texts(texts=out)


__all__ = [
    "ARSamplingParams",
    "ARStage",
    "ARStep",
    "concat_optional_tensors",
    "decode_text_segment",
    "left_pad_prompt",
    "pack_generated_text_segment",
    "resolve_ar_stop_ids",
    "select_last_lm_head_row",
]
