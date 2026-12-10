"""Flux3KleinPipeline — ``Sample → Sample`` text-to-image for FLUX.3 Image Klein."""

from __future__ import annotations

from typing import Optional

from unirl.models.flux2_klein.pipeline import Flux2KleinPipeline
from unirl.models.flux2_klein.vae import Flux2KleinVAEDecodeStage
from unirl.sde.kernels import DanceSDEStrategy, StepStrategy
from unirl.sde.runtime import FlowMatchSchedulePolicy

from .bundle import Flux3KleinBundle
from .config import Flux3KleinPipelineConfig
from .diffusion import Flux3KleinDiffusionStage, Flux3KleinDiffusionStep
from .text_embed import Flux3KleinTextEmbedStage


class Flux3KleinPipeline(Flux2KleinPipeline):
    """FLUX.3 Image Klein text-to-image; reuses the FLUX.2-klein ``generate`` and VAE decode."""

    def __init__(
        self,
        *,
        bundle: Flux3KleinBundle,
        strategy: Optional[StepStrategy] = None,
        shift: float = 6.93,
        autocast_precision: str = "bf16",
        trajectory_precision: str = "bf16",
        logprob_precision: str = "fp32",
        batch_replay_steps: bool = False,
    ) -> None:
        super().__init__(
            bundle=bundle,
            text_embed=Flux3KleinTextEmbedStage(bundle),
            diffusion=Flux3KleinDiffusionStage(
                model=bundle,
                step=Flux3KleinDiffusionStep(),
                strategy=strategy if strategy is not None else DanceSDEStrategy(),
                autocast_precision=autocast_precision,
                trajectory_precision=trajectory_precision,
                logprob_precision=logprob_precision,
                batch_replay_steps=batch_replay_steps,
            ),
            vae_decode=Flux2KleinVAEDecodeStage(bundle),
            shift=shift,
        )

    def build_schedule_policy(self) -> FlowMatchSchedulePolicy:
        """Constant-shift schedule; the checkpoint ships no ``scheduler/`` config."""
        return FlowMatchSchedulePolicy.static_only(self.shift)

    @classmethod
    def from_config(
        cls,
        config: Flux3KleinPipelineConfig,
        *,
        strategy: Optional[StepStrategy] = None,
    ) -> "Flux3KleinPipeline":
        """Build the full pipeline from a config."""
        return cls(
            bundle=Flux3KleinBundle.from_config(config),
            strategy=strategy,
            shift=config.shift,
            autocast_precision=config.autocast_precision,
            trajectory_precision=config.trajectory_precision,
            logprob_precision=config.logprob_precision,
            batch_replay_steps=config.batch_replay_steps,
        )


__all__ = ["Flux3KleinPipeline"]
