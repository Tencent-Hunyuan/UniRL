"""Stage-driven algorithm base class."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Tuple, Type

import torch

from unirl.distributed.group.remote import Remote
from unirl.types.loss_agg import LossAggMode, parse_loss_agg_mode
from unirl.types.segments.text import TextSegment

if TYPE_CHECKING:
    from unirl.types.conditions import Condition
    from unirl.types.sample import Part
    from unirl.types.segments.base import Segment


def typed_conditions(
    conditions: Mapping[str, "Condition"],
    conditions_cls: Optional[Type[Any]],
) -> Any:
    """Reconstruct the stage's typed conditions container from the dict shape."""
    if conditions_cls is None:
        return conditions
    return conditions_cls.from_dict(dict(conditions))


def prepare_ar_logp_anchor(
    *,
    stage: Any,
    conditions: Mapping[str, "Condition"],
    segment: "TextSegment",
    conditions_cls: Optional[Type[Any]],
    old_logp_source: str,
    sampling_temperature: float,
) -> None:
    """Freeze an AR rollout- or replay-sourced log-prob anchor."""
    if segment.log_probs is None:
        return
    if old_logp_source != "replay":
        return
    if segment.rollout_log_probs is None:
        segment.rollout_log_probs = segment.log_probs.detach().cpu().clone()
    if segment.tokens is None or segment.tokens.shape[0] == 0:
        return
    typed_conds = typed_conditions(conditions, conditions_cls)
    with torch.no_grad():
        frozen = stage.replay(typed_conds, segment=segment, temperature=sampling_temperature)
    segment.log_probs = frozen.detach().cpu()


def gather_sde_field(
    tensor: Optional[torch.Tensor],
    sde_indices: Optional[torch.Tensor],
    target_steps: List[int],
    *,
    field_name: str = "field",
) -> torch.Tensor:
    """Gather slices from a segment's SDE-aligned tensor by step index."""
    if tensor is None or sde_indices is None:
        raise ValueError(
            f"gather_sde_field: {field_name} or sde_indices is None "
            f"(ensure prepare_segment ran before compute_loss_and_backward)."
        )
    target_t = torch.tensor(target_steps, dtype=sde_indices.dtype, device=sde_indices.device)
    sort_order = sde_indices.argsort()
    sde_indices = sde_indices[sort_order]
    tensor = tensor[:, sort_order.tolist()]
    positions = torch.searchsorted(sde_indices, target_t)
    positions = positions.clamp(max=sde_indices.shape[0] - 1)
    if (sde_indices[positions] != target_t).any():
        bad = [int(t) for t, p in zip(target_steps, positions) if sde_indices[p] != t]
        raise ValueError(
            f"gather_sde_field({field_name}): target steps {bad} not in sde_indices={sde_indices.tolist()}"
        )
    return tensor[:, positions.tolist()]


def select_active_tokens(mask: Optional[torch.Tensor], *tensors: torch.Tensor) -> Tuple[torch.Tensor, ...]:
    """Select detached ``loss_mask``-active elements for metrics."""
    detached = tuple(t.detach() for t in tensors)
    if mask is None:
        return detached
    indices = (mask.to(device=detached[0].device) > 0).nonzero(as_tuple=True)[0]
    return tuple(t.index_select(0, indices) for t in detached)


def aggregate_token_losses(
    loss_per_elem: torch.Tensor,
    *,
    lengths: torch.Tensor,
    loss_mask: Optional[torch.Tensor],
    loss_agg_mode: str,
    horizon: int,
) -> torch.Tensor:
    """Reduce packed ``[total_tokens]`` losses per :class:`LossAggMode`; raises ``ValueError`` on an unknown mode."""
    mode = parse_loss_agg_mode(loss_agg_mode, owner="aggregate_token_losses")
    mask: Optional[torch.Tensor] = None
    if loss_mask is not None:
        mask = loss_mask.to(dtype=loss_per_elem.dtype, device=loss_per_elem.device)
        loss_per_elem = loss_per_elem * mask

    if mode is LossAggMode.TOKEN_MEAN:
        # Σ ℓ·m / Σ m over the whole micro.
        if mask is None:
            return loss_per_elem.mean()
        return loss_per_elem.sum() / mask.sum().clamp(min=1)

    split_sizes = lengths.tolist()
    seq_losses = torch.split(loss_per_elem, split_sizes)

    if mode is LossAggMode.SEQ_MEAN_TOKEN_SUM_NORM:
        # mean_s(Σ_t ℓ·m) / horizon; a fully-masked sequence contributes 0 and still counts in mean_s.
        return torch.stack([s.sum() for s in seq_losses]).mean() / float(horizon)

    if mode is LossAggMode.SEQ_MEAN_TOKEN_MEAN:
        # mean_s(Σ_t ℓ·m / max(Σ_t m, 1)); a fully-masked sequence contributes 0 and still counts in mean_s.
        if mask is None:
            seq_means = [s.mean() if s.numel() else s.new_zeros(()) for s in seq_losses]
        else:
            seq_mask_sums = [m.sum().clamp(min=1) for m in torch.split(mask, split_sizes)]
            seq_means = [s.sum() / n for s, n in zip(seq_losses, seq_mask_sums)]
        return torch.stack(seq_means).mean()

    raise ValueError(f"aggregate_token_losses: no reduction implemented for {mode!r}")


def rollout_replay_logp_absdiff(
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Per-token |Δlogp| between rollout and replay — AR train-rollout drift gauge."""
    with torch.no_grad():
        new_logp, old_logp = select_active_tokens(mask, new_logp, old_logp)
        if new_logp.numel() == 0:
            return {}
        absdiff = (new_logp - old_logp).abs()
    return {
        "rollout_replay_logp_absdiff_mean": float(absdiff.mean()),
        "rollout_replay_logp_absdiff_max": float(absdiff.max()),
    }


def rollout_replay_k3(
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Per-token K3 KL estimator between rollout and replay log-probs."""
    with torch.no_grad():
        new_logp, old_logp = select_active_tokens(mask, new_logp, old_logp)
        if new_logp.numel() == 0:
            return {}
        log_r = (new_logp.float() - old_logp.float()).clamp(min=-20.0, max=20.0)
        k3 = torch.expm1(log_r) - log_r
        out = {
            "k3_mean": float(k3.mean()),
            "k3_max": float(k3.max()),
        }
        if k3.numel() >= 2:
            q = torch.quantile(k3.float(), torch.tensor([0.90, 0.99], device=k3.device))
            out["k3_p90"] = float(q[0])
            out["k3_p99"] = float(q[1])
    return out


def resolve_clip_range_from_schedule(clip_range: float, schedule: str, progress: float) -> float:
    """Schedule-aware clip range. Mirrors ``GRPOAlgorithm.get_clip_range``."""
    if schedule == "linear_decay":
        return clip_range * (1.0 - 0.5 * float(progress))
    if schedule == "cosine_decay":
        return clip_range * (0.5 * (1.0 + math.cos(math.pi * float(progress))))
    return clip_range


def grpo_clip_loss(
    *,
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    advantages: torch.Tensor,
    clip_range: float,
    clip_range_high: Optional[float] = None,
    mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """PPO-style clipped objective. Element-wise; reduction is the caller's job."""
    high = clip_range if clip_range_high is None else clip_range_high
    log_diff = new_logp - old_logp
    ratio = torch.exp(log_diff)
    adv = advantages.detach()
    unclipped = -adv * ratio
    clipped = -adv * torch.clamp(ratio, 1.0 - clip_range, 1.0 + high)
    loss_per_elem = torch.maximum(unclipped, clipped)

    ratio, log_diff = select_active_tokens(mask, ratio, log_diff)
    if ratio.numel() == 0:
        return loss_per_elem, {}
    if ratio.numel() > 1:
        ratio_std = ratio.std()
    else:
        ratio_std = torch.zeros((), dtype=ratio.dtype, device=ratio.device)
    gt = (ratio - 1.0 > high).float()
    lt = (1.0 - ratio > clip_range).float()
    metrics = {
        "ratio_mean": ratio.mean().detach(),
        "ratio_std": ratio_std.detach(),
        "ratio_min": ratio.min().detach(),
        "ratio_max": ratio.max().detach(),
        "clip_fraction": torch.maximum(gt, lt).mean().detach(),
        "clipfrac_gt_one": gt.mean().detach(),
        "clipfrac_lt_one": lt.mean().detach(),
        "approx_kl": (0.5 * log_diff.pow(2)).mean().detach(),
    }
    return loss_per_elem, metrics


_SC_EPS = 1e-6  # tail-mass floor for the score-centering rho ratio
_SC_DUAL_CLIP = 3.0  # PPO dual-clip bound for negative advantages (reference grid)


def _sc_log_mass(
    log_p: torch.Tensor,
    log_q: torch.Tensor,
    positive: torch.Tensor,
    low: float,
    high: float,
) -> torch.Tensor:
    """``log(q*w(p/q))`` for the PPO-band IS weight; ``-inf`` outside the band (drop)."""
    lo = log_q + math.log(low) if low > 0 else torch.full_like(log_q, -math.inf)
    hi = log_q + math.log(high) if math.isfinite(high) else torch.full_like(log_q, math.inf)
    in_band = torch.where(
        positive,
        log_p <= hi,
        (log_p >= lo) & (log_p <= log_q + math.log(_SC_DUAL_CLIP)),
    )
    return torch.where(in_band, log_p, torch.full_like(log_p, -math.inf))


def _ppo_band_weight(
    log_ratio: torch.Tensor,
    advantages: torch.Tensor,
    *,
    clip_range: float,
    clip_range_high: Optional[float] = None,
) -> torch.Tensor:
    """Detached PPO-band IS weight ``w(r)``; ``r`` inside the band, ``0`` outside it."""
    high = clip_range if clip_range_high is None else clip_range_high
    clipped = log_ratio.detach().float().clamp(min=-20.0, max=20.0)
    positive = advantages.detach() >= 0
    return torch.exp(_sc_log_mass(clipped, torch.zeros_like(clipped), positive, 1.0 - clip_range, 1.0 + high)).detach()


def score_centered_scores(
    *,
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    advantages: torch.Tensor,
    center_new_logp: torch.Tensor,
    center_old_logp: torch.Tensor,
    is_mode: str = "ppo",
    clip_range: float = 0.2,
    clip_range_high: Optional[float] = None,
    mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Centered score ``w*logp(y) - Σ sg(residual)*logp_head`` per token ``[total_tokens]``; see `README.md` Gotchas."""
    if is_mode not in ("ppo", "none"):
        raise ValueError(f"score_centered_scores: is_mode must be 'ppo' or 'none'; got {is_mode!r}")
    if center_new_logp.ndim != 2 or center_new_logp.shape != center_old_logp.shape:
        raise ValueError(
            f"score_centered_scores: center log-probs must share shape [total_tokens, K]; "
            f"got {tuple(center_new_logp.shape)} vs {tuple(center_old_logp.shape)}"
        )
    if int(center_new_logp.shape[0]) != int(new_logp.shape[0]):
        raise ValueError(
            f"score_centered_scores: center rows {int(center_new_logp.shape[0])} "
            f"!= new_logp rows {int(new_logp.shape[0])}"
        )
    head_old = center_old_logp.float().detach()
    valid = torch.isfinite(head_old)
    head_new = torch.where(valid, center_new_logp.float(), 0.0)
    pos = advantages.detach() >= 0
    if is_mode == "none":
        w_token = torch.ones_like(new_logp.float())
        mass = torch.exp(head_old)
    else:
        high = clip_range if clip_range_high is None else clip_range_high
        low = 1.0 - clip_range
        w_token = _ppo_band_weight(new_logp - old_logp, advantages, clip_range=clip_range, clip_range_high=high)
        mass = torch.exp(_sc_log_mass(head_new.detach(), head_old, pos.unsqueeze(-1), low, 1.0 + high))
    p_head = torch.exp(head_new.detach()) * valid
    q_head = torch.exp(head_old) * valid
    rho = (1.0 - q_head.sum(-1)).clamp_min(_SC_EPS) / (1.0 - p_head.sum(-1)).clamp_min(_SC_EPS)
    if is_mode == "none":
        alpha = rho
    else:
        alpha = torch.exp(_sc_log_mass(torch.zeros_like(rho), torch.log(rho), pos, low, 1.0 + high))
    residual = (mass - alpha.unsqueeze(-1) * p_head).detach()
    scores = w_token.detach() * new_logp.float() - (residual * head_new).sum(-1)
    if mask is None:
        metrics = {"score_centering_frac_masked": (w_token == 0).float().mean().detach()}
    else:
        active = (mask.to(device=w_token.device) > 0).float()
        metrics = {
            "score_centering_frac_masked": (((w_token == 0) * active).sum() / active.sum().clamp_min(1)).detach()
        }
    return scores, metrics


def gaussian_kl_div(p: torch.Tensor, q: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Per-element Gaussian KL ``(p-q)^2 / (2 sigma^2)``; ``sigma`` ``[S']`` broadcasts over ``[B, S', *latent]``."""
    sigma = sigma.reshape(1, -1, *([1] * (p.ndim - 2)))
    return (p - q) ** 2 / (2 * sigma**2)


def transition_sigma(
    stage: Any,
    *,
    segment: "Segment",
    target_steps: List[int],
    eta: float,
    device: torch.device,
    add_coefficient: bool = True,
) -> torch.Tensor:
    """Per-step SDE transition std ``sigma_t`` ``[S']``; ``gaussian_kl_div`` broadcasts it against the means."""
    if not add_coefficient:
        return torch.ones(len(target_steps), device=device)
    if segment.sigmas is None:
        raise ValueError("transition_sigma requires segment.sigmas (add_coefficient=True).")
    sigmas = segment.sigmas.to(device=device, dtype=torch.float32)
    idx = torch.tensor(target_steps, dtype=torch.long, device=device)
    s = sigmas[idx]
    s_next = sigmas[idx + 1]
    sigma_max = sigmas[1] if int(sigmas.shape[0]) > 1 else torch.tensor(0.99, device=device, dtype=sigmas.dtype)
    return stage.strategy.transition_std(sigma=s, sigma_next=s_next, eta=eta, sigma_max=sigma_max)


def reference_kl_loss(
    stage: Any,
    ref_model: Any,
    *,
    conditions: Any,
    segment: "Segment",
    params: Any,
    target_steps: List[int],
    new_means: Optional[torch.Tensor],
    algo: str,
) -> torch.Tensor:
    """Mean Gaussian KL(pi_theta || pi_ref) over ``[B, S']`` per-step means; grad flows through ``new_means`` only."""
    if new_means is None:
        raise RuntimeError(
            f"{algo}: beta>0 requires stage.replay() to return prev_sample_means, "
            "but got None. Ensure the stage's replay method produces means."
        )
    from unirl.train.lora import adapters_disabled

    with torch.no_grad(), adapters_disabled(ref_model):
        result = stage.replay(conditions, segment=segment, params=params, step_indices=target_steps)
    if result.prev_sample_means is None:
        raise RuntimeError(
            "reference_kl_loss: stage.replay() returned prev_sample_means=None "
            "for the adapter-disabled reference forward."
        )
    ref_means = result.prev_sample_means.detach().to(dtype=new_means.dtype, device=new_means.device)
    sigma_t = transition_sigma(
        stage,
        segment=segment,
        target_steps=target_steps,
        eta=params.eta,
        device=new_means.device,
        add_coefficient=True,
    )
    kl_per_elem = gaussian_kl_div(new_means, ref_means, sigma_t)
    return kl_per_elem.mean(dim=tuple(range(2, kl_per_elem.ndim))).mean()


def resolve_reference_model(backend: Any, *, beta: float, algo: str, coef_name: str = "beta") -> Any:
    """Resolve the trainable model for the adapter-disabled reference replay, or None."""
    coef = float(beta)
    if not math.isfinite(coef) or coef < 0.0:
        raise ValueError(f"{algo}: {coef_name} must be finite and >= 0; got {beta!r}.")
    if coef == 0.0:
        return None
    if backend is None or backend.model is None:
        raise ValueError(
            f"{algo}: {coef_name}>0 needs the trainable model to define the reference policy, but "
            f"no `backend` was injected. The v2 DiffusionTrainer injects it when the "
            f"algorithm declares requires_backend=True or requires_ema_rollout=True."
        )
    model = backend.model
    if not any("lora_" in name for name, _ in model.named_parameters()):
        raise ValueError(
            f"{algo}: {coef_name}>0 anchors the policy to the LoRA-disabled base model (reference "
            f"policy), which requires a LoRA adapter, but the trainable model has none. Use "
            f"a LoRA recipe, or set {coef_name}=0."
        )
    return model


def slice_step_chunks(target_steps: List[int], chunk_size: Optional[int]) -> List[List[int]]:
    """Slice ``target_steps`` into ``chunk_size`` windows (single full slice when ``None``)."""
    if chunk_size is None:
        return [target_steps]
    return [target_steps[i : i + chunk_size] for i in range(0, len(target_steps), chunk_size)]


def require_timestep_chunk_size(timestep_chunk_size: Optional[int], *, algo: str) -> None:
    """Validate that ``timestep_chunk_size`` is ``None`` or a positive non-bool ``int``."""
    if timestep_chunk_size is not None and (
        not isinstance(timestep_chunk_size, int) or isinstance(timestep_chunk_size, bool) or timestep_chunk_size < 1
    ):
        raise ValueError(f"{algo}: timestep_chunk_size must be a positive int; got {timestep_chunk_size!r}")


def require_replay_anchor_for_batched_replay(stage: Any, old_logp_source: str, *, algo: str) -> None:
    """Reject ``batch_replay_steps`` paired with a rollout-sourced π_old anchor."""
    if not getattr(stage, "batch_replay_steps", False):
        return
    if old_logp_source != "replay":
        raise ValueError(
            f"{algo}: pipeline.batch_replay_steps=True requires old_logp_source='replay', "
            f"got {old_logp_source!r}. The batched replay path is numerically equivalent to "
            f"the serial one but not bit-identical to the rollout forward, so a "
            f"rollout-sourced anchor puts the PPO ratio outside clip_range. Set "
            f"old_logp_source='replay', or disable pipeline.batch_replay_steps."
        )


@dataclass(frozen=True)
class LossNorm:
    """One update's loss denominator for one track; see ``train/README.md`` Gotchas."""

    denominator: float  # DP-global loss units over the update
    grad_world: int  # ranks FSDP averages gradients over


@dataclass(frozen=True)
class AlgorithmStepResult:
    """A tensor loss and its metrics are detached device scalars pending optimizer-boundary extraction."""

    loss: float | torch.Tensor
    metrics: Mapping[str, Any]
    num_steps_or_tokens: int
    has_backward: bool


def zero_loss_backward(log_probs: torch.Tensor, values: Optional[torch.Tensor] = None) -> AlgorithmStepResult:
    """Backpropagate zero through AR replay outputs for a fully masked micro."""
    loss = log_probs[:0].sum()
    if values is not None:
        loss = loss + values[:0].sum()
    loss.backward()
    return AlgorithmStepResult(loss=0.0, metrics={}, num_steps_or_tokens=0, has_backward=True)


class BaseAlgorithmConfig(ABC):
    """Marker base for all algorithm config dataclasses."""


class StageAlgorithm(Remote, ABC):
    """Pure (conditions, segment, advantages) → loss; holds its stage."""

    requires_ema_rollout: bool = False
    supports_multi_update: bool = False
    required_num_updates: Optional[int] = None
    requires_backend: bool = False
    requires_advantages: bool = True
    first_update_self_anchor: bool = False
    requires_per_sample_sde_index: bool = False
    recomputes_anchor: bool = False
    supports_first_update_ratio: Optional[bool] = None
    anchor_fields: Tuple[str, ...] = ()
    loss_agg_mode: Optional[str] = None  # LossAggMode value; None = no AR token reduction

    @property
    def update_group_size(self) -> Optional[int]:
        """Optional prompt group size for prompt-balanced two-update membership."""
        return None

    def validate_part(self, part: "Part") -> None:
        """Optional full-shard preflight before anchor slicing or model execution."""
        return None

    def prepare_segment(
        self,
        *,
        conditions: Mapping[str, "Condition"],
        segment: "Segment",
    ) -> None:
        """Optional pre-step hook called once before the multi-update loop."""
        return None

    def prepare_part(self, part: "Part") -> "Part":
        """Optional post-anchor hook over the complete arranged worker shard."""
        return part

    def loss_units(self, part: "Part") -> Optional[torch.Tensor]:
        """Per-row loss units ``[rows]`` (valid tokens under ``token-mean``); ``None`` = one per row (sample share)."""
        if self.loss_agg_mode != LossAggMode.TOKEN_MEAN:
            return None
        owner = type(self).__name__
        segment = part.segment
        if not isinstance(segment, TextSegment):
            raise ValueError(
                f"{owner}: loss_agg_mode='token-mean' requires a TextSegment; got {type(segment).__name__}."
            )
        cu = segment.cu_seqlens
        loss_mask = segment.loss_mask
        if loss_mask is not None and cu is not None:
            csum = torch.nn.functional.pad(loss_mask.cumsum(0, dtype=torch.float64), (1, 0))
            return csum[cu[1:]] - csum[cu[:-1]]
        if segment.lengths is not None:
            return segment.lengths
        raise ValueError(
            f"{owner}: loss_agg_mode='token-mean' requires a packed segment "
            "(cu_seqlens/lengths) — build it via TextSegment.pack(...)."
        )

    @abstractmethod
    def compute_loss_and_backward(
        self,
        *,
        conditions: Mapping[str, "Condition"],
        segment: "Segment",
        advantages: Optional[torch.Tensor],
        training_progress: float,
        loss_scale: float,
    ) -> AlgorithmStepResult:
        """Loss for one micro-batch, then ``.backward()``; ``advantages [B]``, ``training_progress`` in ``[0, 1]``."""
        ...


__all__ = [
    "AlgorithmStepResult",
    "BaseAlgorithmConfig",
    "LossNorm",
    "StageAlgorithm",
    "aggregate_token_losses",
    "gather_sde_field",
    "gaussian_kl_div",
    "grpo_clip_loss",
    "prepare_ar_logp_anchor",
    "reference_kl_loss",
    "require_replay_anchor_for_batched_replay",
    "require_timestep_chunk_size",
    "resolve_clip_range_from_schedule",
    "resolve_reference_model",
    "rollout_replay_k3",
    "rollout_replay_logp_absdiff",
    "score_centered_scores",
    "select_active_tokens",
    "slice_step_chunks",
    "transition_sigma",
    "typed_conditions",
    "zero_loss_backward",
]
