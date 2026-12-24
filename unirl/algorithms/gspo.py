"""Stage-driven ``GSPO`` (Group Sequence Policy Optimization) over a ``TextSegment``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple, Type

import torch

from unirl.config.require import require
from unirl.models.types.replay_result import ReplayResult
from unirl.types.conditions import Condition
from unirl.types.segments.text import TextSegment

from .base import (
    AlgorithmStepResult,
    BaseAlgorithmConfig,
    StageAlgorithm,
    grpo_clip_loss,
    ppo_band_weight,
    prepare_ar_logp_anchor,
    resolve_clip_range_from_schedule,
    rollout_replay_k3,
    rollout_replay_logp_absdiff,
    score_centered_scores,
    typed_conditions,
    zero_loss_backward,
)


@dataclass
class GSPOConfig(BaseAlgorithmConfig):
    stage_attr: str = "ar"
    conditions_cls: str = ""
    clip_range: float = 3e-4
    clip_schedule: str = "constant"
    old_logp_source: str = "rollout"
    score_centering: bool = False


class GSPO(StageAlgorithm):
    """Sequence-level GSPO over an AR ``TextSegment`` via ``ARStage.replay``."""

    supports_multi_update = True
    anchor_fields = ("log_probs", "rollout_log_probs")

    @property
    def recomputes_anchor(self) -> bool:
        return self.old_logp_source == "replay"

    _MAX_LOG_RATIO = 10.0

    def __init__(
        self,
        *,
        stage: Any = None,
        pipeline: Any = None,
        stage_attr: str = "ar",
        clip_range: float = 3e-4,
        clip_schedule: str = "constant",
        clip_range_high: Optional[float] = None,
        conditions_cls: Optional[Type[Any]] = None,
        sampling_temperature: Optional[float] = None,
        old_logp_source: str = "rollout",
        score_centering: bool = False,
    ) -> None:
        super().__init__()
        if stage is None and pipeline is None:
            raise ValueError("GSPO: either `stage` or `pipeline` must be provided")
        if stage is None:
            stage = getattr(pipeline, stage_attr)
        self.stage = stage
        self.clip_range = float(clip_range)
        self.clip_range_high = None if clip_range_high is None else float(clip_range_high)
        self.clip_schedule = str(clip_schedule)
        self.conditions_cls = conditions_cls
        if sampling_temperature is None:
            from unirl.types.sampling import ARSamplingParams

            sampling_temperature = ARSamplingParams.__dataclass_fields__["temperature"].default
        self.sampling_temperature = float(sampling_temperature)
        self.old_logp_source = str(old_logp_source).strip().lower()
        if self.old_logp_source not in ("rollout", "replay"):
            raise ValueError(f"GSPO: old_logp_source must be 'rollout' or 'replay'; got {old_logp_source!r}")
        self.score_centering = bool(score_centering)
        if self.score_centering:
            require(
                self.old_logp_source == "rollout",
                "GSPO: score_centering=True requires old_logp_source='rollout' "
                "(the sampler distribution q must be the rollout log-probs)",
            )
            require(
                bool(getattr(stage, "supports_center_replay", False)),
                f"GSPO: score_centering=True requires a stage with supports_center_replay=True; "
                f"got {type(stage).__name__} (enable a Qwen3 AR stage or set score_centering=False)",
            )

    def prepare_segment(
        self,
        *,
        conditions: Mapping[str, Condition],
        segment: "TextSegment",
    ) -> None:
        """Freeze the selected π_old anchor before optimizer updates."""
        prepare_ar_logp_anchor(
            stage=self.stage,
            conditions=conditions,
            segment=segment,
            conditions_cls=self.conditions_cls,
            old_logp_source=self.old_logp_source,
            sampling_temperature=self.sampling_temperature,
        )

    def compute_loss_and_backward(
        self,
        *,
        conditions: Mapping[str, Condition],
        segment: "TextSegment",
        advantages: torch.Tensor,
        training_progress: float,
        loss_scale: float,
    ) -> AlgorithmStepResult:
        if segment.tokens is None or segment.lengths is None or segment.log_probs is None:
            return AlgorithmStepResult(loss=0.0, metrics={}, num_steps_or_tokens=0, has_backward=False)
        if int(segment.tokens.shape[0]) == 0:
            return AlgorithmStepResult(loss=0.0, metrics={}, num_steps_or_tokens=0, has_backward=False)

        typed_conds = typed_conditions(conditions, self.conditions_cls)
        center_new_logp = None
        if self.score_centering:
            if segment.center_ids is None or segment.center_log_probs is None:
                raise ValueError(
                    "GSPO: score_centering=True requires segment.center_ids/center_log_probs "
                    "(set sampling.logprob_top_k > 0 so the rollout engine captures sampler top-k log-probs)"
                )
            result = self.stage.replay(
                typed_conds, segment=segment, temperature=self.sampling_temperature, center_ids=segment.center_ids
            )
            if not isinstance(result, ReplayResult) or result.center_log_probs is None:
                raise ValueError(
                    "GSPO: score_centering=True but stage replay returned no center_log_probs "
                    f"(got {type(result).__name__}); the stage must declare supports_center_replay=True"
                )
            center_new_logp = result.center_log_probs
            new_logp = result.log_probs
        else:
            new_logp = self.stage.replay(typed_conds, segment=segment, temperature=self.sampling_temperature)
        old_logp = segment.log_probs.to(dtype=new_logp.dtype, device=new_logp.device)

        clip_range = resolve_clip_range_from_schedule(self.clip_range, self.clip_schedule, training_progress)
        clip_high = (
            None
            if self.clip_range_high is None
            else resolve_clip_range_from_schedule(self.clip_range_high, self.clip_schedule, training_progress)
        )

        log_ratio, seq_adv, valid = self._reduce_to_sequences(
            new_logp,
            old_logp,
            advantages,
            segment.lengths,
            loss_mask=segment.loss_mask,
        )
        if not bool(valid.any()):
            return zero_loss_backward(new_logp)

        log_ratio = log_ratio.clamp(max=self._MAX_LOG_RATIO)
        if self.score_centering:
            lengths_dev = segment.lengths.to(new_logp.device)
            adv_per_token = torch.repeat_interleave(
                advantages.detach().to(dtype=new_logp.dtype, device=new_logp.device), lengths_dev
            )
            center_old_logp = segment.center_log_probs.to(dtype=center_new_logp.dtype, device=center_new_logp.device)
            scores, _sc_metrics = score_centered_scores(
                new_logp=new_logp,
                old_logp=old_logp,
                advantages=adv_per_token,
                center_new_logp=center_new_logp,
                center_old_logp=center_old_logp,
                is_mode="none",
                mask=segment.loss_mask,
            )
            num_seqs = int(lengths_dev.shape[0])
            seg_ids = torch.repeat_interleave(torch.arange(num_seqs, device=new_logp.device), lengths_dev)
            if segment.loss_mask is not None:
                token_mask = segment.loss_mask.to(dtype=scores.dtype, device=scores.device)
                masked_scores = scores * token_mask
                denom = scores.new_zeros(num_seqs).index_add(0, seg_ids, token_mask)
            else:
                masked_scores = scores
                denom = lengths_dev.to(scores.dtype)
            seq_score = scores.new_zeros(num_seqs).index_add(0, seg_ids, masked_scores) / denom.clamp(min=1)
            w_seq = ppo_band_weight(log_ratio, seq_adv, clip_range=clip_range, clip_range_high=clip_high)
            loss_per_seq = -seq_adv * w_seq * seq_score
            ratio_metrics = {
                "score_centering_frac_masked": ((w_seq == 0) & valid).float().sum() / valid.float().sum().clamp(min=1)
            }
        else:
            loss_per_seq, ratio_metrics = grpo_clip_loss(
                new_logp=log_ratio,
                old_logp=torch.zeros_like(log_ratio),
                advantages=seq_adv,
                clip_range=clip_range,
                clip_range_high=clip_high,
                mask=valid,
            )
        # Invalid rows score 0 but stay in the mean: micros are weighted by sample share.
        loss = (loss_per_seq * valid.to(loss_per_seq.dtype)).mean()
        (loss * loss_scale).backward()

        rollout_logp = (segment.rollout_log_probs if segment.rollout_log_probs is not None else segment.log_probs).to(
            dtype=new_logp.dtype, device=new_logp.device
        )
        metrics: Dict[str, Any] = {
            "policy_loss": float(loss.detach().item()),
            "clip_range": float(clip_range),
            **rollout_replay_logp_absdiff(new_logp, rollout_logp, segment.loss_mask),
            **rollout_replay_k3(new_logp, rollout_logp, segment.loss_mask),
            **{k: float(v.item()) for k, v in ratio_metrics.items()},
        }
        return AlgorithmStepResult(
            loss=float(loss.detach().item()),
            metrics=metrics,
            num_steps_or_tokens=int(new_logp.shape[0]),
            has_backward=True,
        )

    @staticmethod
    def _reduce_to_sequences(
        new_logp: torch.Tensor,
        old_logp: torch.Tensor,
        advantages: torch.Tensor,
        lengths: torch.Tensor,
        *,
        loss_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mean token log-ratio, advantage and active-token validity per sequence, each ``[B]``."""
        device = new_logp.device
        lengths = lengths.to(device)
        num_seqs = int(lengths.shape[0])
        if int(advantages.shape[0]) != num_seqs:
            raise ValueError(f"GSPO: advantages batch={int(advantages.shape[0])} != sequences={num_seqs}")

        seg_ids = torch.repeat_interleave(torch.arange(num_seqs, device=device), lengths)
        token_log_ratio = new_logp - old_logp
        if loss_mask is not None:
            mask = loss_mask.to(dtype=new_logp.dtype, device=device)
            token_log_ratio = token_log_ratio * mask
            denom = new_logp.new_zeros(num_seqs).index_add(0, seg_ids, mask)
            valid = denom > 0
        else:
            denom = lengths.to(new_logp.dtype)
            valid = lengths > 0

        denom = denom.clamp(min=1)
        log_ratio = new_logp.new_zeros(num_seqs).index_add(0, seg_ids, token_log_ratio) / denom
        seq_adv = advantages.detach().to(dtype=new_logp.dtype, device=device)
        return log_ratio, seq_adv, valid


__all__ = ["GSPO", "GSPOConfig"]
