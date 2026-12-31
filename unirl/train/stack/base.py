"""Shared train-stack base class, step result type, and per-update aggregation."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING, List, Mapping, Sequence, Tuple

import torch.nn as nn

from unirl.algorithms.base import AlgorithmStepResult
from unirl.distributed.group.remote import Remote
from unirl.distributed.tensor.batch import _move_value
from unirl.train.backend.veomni.ep.router_replay import patch_moe_router_replay
from unirl.types.segments import TextSegment
from unirl.types.segments.latent import LatentSegment
from unirl.utils.metrics import aggregate_numeric_metrics

if TYPE_CHECKING:
    from unirl.algorithms.base import StageAlgorithm
    from unirl.train.backend.fsdp import FSDPBackend
    from unirl.types.sample import Part


@dataclass(frozen=True)
class TrainStepResult:
    """Result of one ``train_track`` call, possibly spanning multiple optimizer updates."""

    loss: float
    grad_norm: float
    lr: float
    has_backward: bool
    micros: List[AlgorithmStepResult]
    metrics: Mapping[str, object]
    # Steps that committed; a no-backward or non-finite grad norm contributes 0.
    optimizer_updates: int
    per_update: Tuple[Mapping[str, object], ...] = ()


def aggregate_update_results(
    results: List["TrainStepResult"], *, include_per_update: bool = False
) -> "TrainStepResult":
    """Collapse one rollout's per-update results into a single summary."""
    if len(results) == 1:
        return results[0]
    n = len(results)
    micros: List[AlgorithmStepResult] = [m for r in results for m in r.micros]
    metrics = aggregate_numeric_metrics([r.metrics for r in results if r.metrics])
    aggregated = TrainStepResult(
        loss=sum(r.loss for r in results) / n,
        grad_norm=sum(r.grad_norm for r in results) / n,
        lr=results[-1].lr,
        has_backward=any(r.has_backward for r in results),
        micros=micros,
        metrics=metrics,
        optimizer_updates=sum(r.optimizer_updates for r in results),
    )
    if include_per_update:
        aggregated = replace(
            aggregated,
            per_update=tuple(
                {
                    **r.metrics,
                    "loss": r.loss,
                    "grad_norm": r.grad_norm,
                    "lr": r.lr,
                    "optimizer_updates": r.optimizer_updates,
                }
                for r in results
            ),
        )
    return aggregated


class BaseTrainStack(Remote):
    """Constructor validation and backend lifecycle shared by stacks with independent training loops."""

    def __init__(
        self,
        *,
        fsdp_backend: FSDPBackend,
        algorithms: Sequence[StageAlgorithm],
        micro_batch_size: int,
        max_grad_norm: float,
        num_updates_per_batch: int,
        moe_router_replay: bool = False,
    ) -> None:
        super().__init__()
        owner = type(self).__name__
        for name, value in (("micro_batch_size", micro_batch_size), ("num_updates_per_batch", num_updates_per_batch)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{owner}.{name} must be an int >= 1; got {value!r}.")
        if isinstance(max_grad_norm, bool) or not isinstance(max_grad_norm, (int, float)) or not max_grad_norm > 0.0:
            raise ValueError(f"{owner}.max_grad_norm must be a number > 0; got {max_grad_norm!r}.")
        if not isinstance(moe_router_replay, bool):
            raise TypeError(f"{owner}.moe_router_replay must be a bool; got {moe_router_replay!r}.")
        for algorithm in algorithms:
            required = algorithm.required_num_updates
            if required is not None and num_updates_per_batch != required:
                raise ValueError(
                    f"{type(algorithm).__name__} requires num_updates_per_batch={required} "
                    f"disjoint updates; got {num_updates_per_batch}."
                )
        if num_updates_per_batch > 1:
            for algorithm in algorithms:
                if not algorithm.supports_multi_update:
                    raise ValueError(
                        f"num_updates_per_batch={num_updates_per_batch} requires the old-logp anchor to stay "
                        f"frozen across the N optimizer steps, but {type(algorithm).__name__} sets "
                        "supports_multi_update=False. Set num_updates_per_batch=1."
                    )
        if moe_router_replay:
            for algorithm in algorithms:
                if not algorithm.recomputes_anchor:
                    raise ValueError(
                        f"{owner}.moe_router_replay=True requires every algorithm to recompute its anchor "
                        f"(recomputes_anchor=True), but {type(algorithm).__name__} sets recomputes_anchor=False. "
                        "Set old_logp_source='replay' or disable moe_router_replay."
                    )
                if algorithm.first_update_self_anchor:
                    raise ValueError(
                        f"{owner}.moe_router_replay=True is incompatible with {type(algorithm).__name__} "
                        "(first_update_self_anchor=True skips anchor recomputation on update 0)."
                    )
            model = getattr(fsdp_backend, "model", None)
            if isinstance(model, nn.Module):
                patch_moe_router_replay(model)
        self.fsdp_backend = fsdp_backend
        self.micro_batch_size = micro_batch_size
        self.max_grad_norm = max_grad_norm
        self.num_updates_per_batch = num_updates_per_batch
        self.moe_router_replay = moe_router_replay

    def on_rollout_end(self) -> None:
        """Delegate the rollout boundary to the backend's EMA."""
        self.fsdp_backend.on_rollout_end()

    def _align_track_inputs(self, part: Part) -> None:
        """Move the segment, conditions, and advantages to the training device; media payloads stay on the host."""
        if isinstance(part.segment, TextSegment):
            part.segment.pad_empty_rows()
        device = self.fsdp_backend._device
        if isinstance(part.segment, LatentSegment) and part.segment.art_old_predictions is not None:
            cached = part.segment.art_old_predictions
            part.segment = replace(part.segment, art_old_predictions=None).to_device(device)
            part.segment.art_old_predictions = cached.cpu()
        elif part.segment is not None:
            part.segment = part.segment.to_device(device)
        part.conditions = {k: _move_value(v, device) for k, v in part.conditions.items()}
        if part.advantages is not None:
            part.advantages = part.advantages.to(device=device)

    @cached_property
    def _train_step_profiler(self):
        """Per-worker train-step profiler, or ``None`` unless ``UNIRL_PROFILE`` is set."""
        from unirl.utils.profiling import maybe_build_train_profiler

        return maybe_build_train_profiler(self.fsdp_backend._rank)

    def _current_lr(self) -> float:
        """Learning rate of the optimizer's first param group."""
        return self.fsdp_backend.optimizer.param_groups[0]["lr"]
