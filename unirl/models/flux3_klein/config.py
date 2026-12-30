"""Construction config for the typed FLUX.3 Image Klein pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from unirl.config.validation import validate_precision_type


@dataclass
class Flux3KleinPipelineConfig:
    """Construction args for ``Flux3KleinPipeline.from_config``."""

    pretrained_model_ckpt_path: str
    model_precision: Any = "bf16"

    autocast_precision: str = "bf16"
    trajectory_precision: str = "bf16"
    logprob_precision: str = "fp32"

    batch_replay_steps: bool = False

    shift: float = 6.93

    def __post_init__(self) -> None:
        validate_precision_type(self.model_precision, field="Flux3KleinPipelineConfig.model_precision")


__all__ = ["Flux3KleinPipelineConfig"]
