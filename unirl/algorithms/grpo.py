"""Stage-driven ``GRPO`` over a ``TextSegment``."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Type

import torch

from unirl.config.require import require
from unirl.models.types.replay_result import ReplayResult
from unirl.types.conditions import Condition
from unirl.types.loss_agg import parse_loss_agg_mode
from unirl.types.segments.text import TextSegment

from .base import (
    AlgorithmStepResult,
    BaseAlgorithmConfig,
    StageAlgorithm,
    aggregate_token_losses,
    grpo_clip_loss,
    prepare_ar_logp_anchor,
    resolve_clip_range_from_schedule,
    rollout_replay_k3,
    rollout_replay_logp_absdiff,
    score_centered_scores,
    typed_conditions,
    zero_loss_backward,
)


@dataclass
class GRPOConfig(BaseAlgorithmConfig):
    stage_attr: str = "ar"
    conditions_cls: str = ""
    clip_range: float = 1e-4
    clip_schedule: str = "constant"
    old_logp_source: str = "rollout"
    reinforce: bool = False
    score_centering: bool = False
    score_centering_is: str = "ppo"


class GRPO(StageAlgorithm):
    """GRPO over an AR ``TextSegment`` via ``ARStage.replay``."""

    # Freeze π_old across updates, sourced from rollout or train-side replay.
    supports_multi_update = True
    # Preserve rollout values separately so engine-drift metrics remain valid.
    anchor_fields = ("log_probs", "rollout_log_probs")

    @property
    def recomputes_anchor(self) -> bool:
        return not self.reinforce and self.old_logp_source == "replay"

    @property
    def supports_first_update_ratio(self) -> bool:
        return not self.reinforce and not self.score_centering

    def __init__(
        self,
        *,
        stage: Any = None,
        pipeline: Any = None,
        stage_attr: str = "ar",
        clip_range: float = 1e-4,
        clip_schedule: str = "constant",
        clip_range_high: Optional[float] = None,
        loss_agg_mode: str = "token-mean",
        horizon: int = 8192,
        conditions_cls: Optional[Type[Any]] = None,
        old_logp_source: str = "rollout",
        sampling_temperature: Optional[float] = None,
        reinforce: bool = False,
        score_centering: bool = False,
        score_centering_is: str = "ppo",
    ) -> None:
        super().__init__()
        if stage is None and pipeline is None:
            raise ValueError("GRPO: either `stage` or `pipeline` must be provided")
        if stage is None:
            stage = getattr(pipeline, stage_attr)
        self.stage = stage
        self.old_logp_source = str(old_logp_source).strip().lower()
        require(
            self.old_logp_source in ("rollout", "replay"),
            f"GRPO: old_logp_source must be 'rollout' or 'replay'; got {old_logp_source!r}",
        )
        self.clip_range = float(clip_range)
        self.clip_range_high = None if clip_range_high is None else float(clip_range_high)
        self.clip_schedule = str(clip_schedule)
        self.loss_agg_mode = parse_loss_agg_mode(loss_agg_mode, owner="GRPO").value
        self.horizon = int(horizon)
        self.conditions_cls = conditions_cls
        require(isinstance(score_centering, bool), f"GRPO: score_centering must be a bool; got {score_centering!r}")
        require(
            isinstance(score_centering_is, str),
            f"GRPO: score_centering_is must be a string; got {score_centering_is!r}",
        )
        if sampling_temperature is None:
            from unirl.types.sampling import ARSamplingParams

            sampling_temperature = ARSamplingParams.__dataclass_fields__["temperature"].default
        self.sampling_temperature = float(sampling_temperature)
        require(isinstance(reinforce, bool), f"GRPO: reinforce must be a bool; got {reinforce!r}")
        self.reinforce = reinforce
        self.score_centering = score_centering
        self.score_centering_is = score_centering_is.strip().lower()
        require(
            self.score_centering_is in ("ppo", "none"),
            f"GRPO: score_centering_is must be 'ppo' or 'none'; got {score_centering_is!r}",
        )
        if self.score_centering:
            if self.score_centering_is == "ppo":
                require(
                    math.isfinite(self.clip_range) and self.clip_range >= 0.0,
                    "GRPO: score_centering_is='ppo' requires finite nonnegative clip_range",
                )
                require(
                    self.clip_range_high is None or math.isfinite(self.clip_range_high) and self.clip_range_high >= 0.0,
                    "GRPO: score_centering_is='ppo' requires finite nonnegative clip_range_high",
                )
            require(
                not self.reinforce or self.score_centering_is == "none",
                "GRPO: reinforce=True with score centering requires score_centering_is='none'",
            )
            require(
                math.isfinite(self.sampling_temperature) and self.sampling_temperature > 0.0,
                "GRPO: score centering requires a finite positive sampling_temperature equal to the rollout sampling temperature",
            )
            require(
                self.old_logp_source == "rollout",
                "GRPO: score_centering=True requires old_logp_source='rollout' "
                "(the sampler distribution q must be the rollout log-probs)",
            )
            require(
                bool(getattr(stage, "supports_center_replay", False)),
                f"GRPO: score_centering=True requires a stage with supports_center_replay=True; "
                f"got {type(stage).__name__} (enable a Qwen3 AR stage or set score_centering=False)",
            )

    def prepare_segment(
        self,
        *,
        conditions: Mapping[str, Condition],
        segment: "TextSegment",
    ) -> None:
        """Freeze the selected rollout- or replay-sourced old-policy anchor."""
        if self.reinforce:
            return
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
                    "GRPO: score_centering=True requires segment.center_ids/center_log_probs "
                    "(set sampling.logprob_top_k > 0 so the rollout engine captures sampler top-k log-probs)"
                )
            result = self.stage.replay(
                typed_conds, segment=segment, temperature=self.sampling_temperature, center_ids=segment.center_ids
            )
            if not isinstance(result, ReplayResult) or result.center_log_probs is None:
                raise ValueError(
                    "GRPO: score_centering=True but stage replay returned no center_log_probs "
                    f"(got {type(result).__name__}); the stage must declare supports_center_replay=True"
                )
            center_new_logp = result.center_log_probs
            new_logp = result.log_probs  # [total_tokens]
        else:
            new_logp = self.stage.replay(
                typed_conds, segment=segment, temperature=self.sampling_temperature
            )  # [total_tokens]
        # old_logp = the frozen π_old anchor established by prepare_segment:
        # the rollout log-prob by default, or a train-side replay under
        # old_logp_source='replay'. Either way it stays frozen across all
        # num_updates_per_batch steps (see the supports_multi_update comment).
        old_logp = segment.log_probs.to(dtype=new_logp.dtype, device=new_logp.device)
        drift_metrics = None
        if (self.score_centering or self.reinforce) and segment.loss_mask is not None:
            rollout_logp = (
                segment.rollout_log_probs if segment.rollout_log_probs is not None else segment.log_probs
            ).to(dtype=new_logp.dtype, device=new_logp.device)
            drift_metrics = rollout_replay_logp_absdiff(new_logp, rollout_logp, segment.loss_mask)
            if not drift_metrics:
                return zero_loss_backward(new_logp)
        adv_per_token = self._expand_advantages_to_tokens(
            advantages, segment.lengths, dtype=new_logp.dtype, device=new_logp.device
        )

        clip_range = resolve_clip_range_from_schedule(self.clip_range, self.clip_schedule, training_progress)
        clip_high = (
            None
            if self.clip_range_high is None
            else resolve_clip_range_from_schedule(self.clip_range_high, self.clip_schedule, training_progress)
        )
        if self.score_centering:
            center_old_logp = segment.center_log_probs.to(dtype=center_new_logp.dtype, device=center_new_logp.device)
            scores, ratio_metrics = score_centered_scores(
                new_logp=new_logp,
                old_logp=old_logp,
                advantages=adv_per_token,
                center_new_logp=center_new_logp,
                center_old_logp=center_old_logp,
                is_mode=self.score_centering_is,
                clip_range=clip_range,
                clip_range_high=clip_high,
                mask=segment.loss_mask,
            )
            loss_per_elem = -adv_per_token * scores
        elif self.reinforce:
            loss_per_elem = -adv_per_token.detach() * new_logp
            ratio_metrics = {"reinforce": new_logp.new_ones(())}
        else:
            loss_per_elem, ratio_metrics = grpo_clip_loss(
                new_logp=new_logp,
                old_logp=old_logp,
                advantages=adv_per_token,
                clip_range=clip_range,
                clip_range_high=clip_high,
                mask=segment.loss_mask,
            )

        if not ratio_metrics:
            return zero_loss_backward(new_logp)
        loss = aggregate_token_losses(
            loss_per_elem,
            lengths=segment.lengths,
            loss_mask=segment.loss_mask,
            loss_agg_mode=self.loss_agg_mode,
            horizon=self.horizon,
        )
        (loss * loss_scale).backward()

        rollout_logp = (segment.rollout_log_probs if segment.rollout_log_probs is not None else segment.log_probs).to(
            dtype=new_logp.dtype, device=new_logp.device
        )
        metrics: Dict[str, Any] = {
            "policy_loss": float(loss.detach().item()),
            "clip_range": float(clip_range),
            **(
                drift_metrics
                if drift_metrics is not None
                else rollout_replay_logp_absdiff(new_logp, rollout_logp, segment.loss_mask)
            ),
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
    def _expand_advantages_to_tokens(
        advantages: torch.Tensor,
        lengths: torch.Tensor,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """Expand per-sample ``advantages [B]`` to per-token ``[total_tokens]``."""
        bs = int(advantages.shape[0])
        if int(lengths.shape[0]) != bs:
            raise ValueError(f"GRPO advantage expansion: advantages batch={bs} != lengths={int(lengths.shape[0])}")
        chunks: List[torch.Tensor] = []
        adv_cast = advantages.detach().to(dtype=dtype, device=device)
        for k in range(bs):
            n = int(lengths[k].item())
            if n > 0:
                chunks.append(adv_cast[k].expand(n))
        if not chunks:
            return torch.zeros(0, dtype=dtype, device=device)
        return torch.cat(chunks, dim=0)


__all__ = ["GRPO", "GRPOConfig"]
