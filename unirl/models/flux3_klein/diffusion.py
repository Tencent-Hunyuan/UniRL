"""FLUX.3 Image Klein diffusion — the FLUX.2-klein SDE loop with the FLUX.3 transformer call."""

from __future__ import annotations

import dataclasses
from typing import ClassVar, List, Optional, Tuple

import torch

from unirl.models.flux2_klein.conditions import Flux2KleinConditions
from unirl.models.flux2_klein.diffusion import Flux2KleinDiffusionStage, Flux2KleinDiffusionStep
from unirl.models.flux2_klein.flux2_klein_utils import pack_latents, unpack_latents
from unirl.models.types.replay_result import ReplayResult
from unirl.types.conditions import TextEmbedCondition
from unirl.types.sampling import DiffusionSamplingParams
from unirl.types.segments.latent import LatentSegment

from .bundle import Flux3KleinBundle

IMAGE_ROPE_SCALE = 0.5


def _trim_conditions(conditions: Flux2KleinConditions) -> Flux2KleinConditions:
    """Drop concat zero-padding beyond each slot's shared text window; one host sync per call."""
    candidates = {"text": conditions.text, "negative_text": conditions.negative_text}
    slots = {name: cond for name, cond in candidates.items() if cond is not None and cond.attn_mask is not None}
    if not slots:
        return conditions
    bounds = torch.stack([torch.stack(torch.aminmax(c.attn_mask.sum(dim=1))) for c in slots.values()]).tolist()
    trimmed = {}
    for (name, cond), (shortest, longest) in zip(slots.items(), bounds):
        if shortest != longest:
            raise ValueError(
                f"Flux3KleinDiffusionStage: {name} mixes text windows of {shortest} and {longest} tokens in one "
                "forward batch. FLUX.3 attends to window padding, so a batch must hold one prompt: set the "
                "rollout forward_batch_size and eval_samples_per_prompt to sampling.samples_per_prompt."
            )
        trimmed[name] = TextEmbedCondition(embeds=cond.embeds[:, :longest], attn_mask=cond.attn_mask[:, :longest])
    return dataclasses.replace(conditions, **trimmed)


class Flux3KleinDiffusionStep(Flux2KleinDiffusionStep):
    """Per-step FLUX.3 kernel; inherits the FLUX.2-klein SDE step and only replaces the transformer call."""

    def predict_noise(
        self,
        model: Flux3KleinBundle,
        sample: torch.Tensor,
        sigma: torch.Tensor,
        conditions: Flux2KleinConditions,
        *,
        guidance_scale: float,
    ) -> torch.Tensor:
        """Velocity for the patchified latent ``[B, 128, H_pat, W_pat]``; true CFG runs two forwards."""
        if conditions.text is None or conditions.text.embeds is None:
            raise ValueError("Flux3KleinDiffusionStep.predict_noise: conditions.text.embeds is None")
        if conditions.image_latent is not None:
            raise NotImplementedError("Flux3KleinDiffusionStep.predict_noise: reference images are not supported")

        batch_size, _, latent_h, latent_w = sample.shape
        device = sample.device
        packed = pack_latents(sample).to(dtype=model.dtype)  # [B, H_pat*W_pat, 128]
        timestep = sigma.float().expand(batch_size).to(device)  # [B], flow time in [0, 1]

        zero = torch.zeros(1, device=device)
        rows = torch.arange(latent_h, device=device) * IMAGE_ROPE_SCALE
        cols = torch.arange(latent_w, device=device) * IMAGE_ROPE_SCALE
        img_ids = torch.cartesian_prod(zero, rows, cols, zero)  # [H_pat*W_pat, 4] as (t, h, w, l)

        def velocity(text: TextEmbedCondition) -> torch.Tensor:
            embeds = text.embeds.to(dtype=model.dtype)  # [B, L, 20480]
            tokens = torch.arange(embeds.shape[1], device=device, dtype=torch.float32)
            return model.transformer(
                hidden_states=packed,
                encoder_hidden_states=embeds,
                timestep=timestep,
                img_ids=img_ids,
                txt_ids=torch.cartesian_prod(zero, zero, zero, tokens),  # [L, 4]
                return_dict=False,
            )[0]

        noise_pred = velocity(conditions.text)
        if guidance_scale > 1.0:
            if conditions.negative_text is None or conditions.negative_text.embeds is None:
                raise ValueError("Flux3KleinDiffusionStep.predict_noise: guidance_scale > 1 needs negative_text")
            negative = velocity(conditions.negative_text)
            noise_pred = negative + guidance_scale * (noise_pred - negative)
        return unpack_latents(noise_pred, latent_h, latent_w)


class Flux3KleinDiffusionStage(Flux2KleinDiffusionStage):
    """FLUX.3 rollout stage; trims the text window once per call, then runs the FLUX.2-klein loop."""

    _no_split_modules: ClassVar[Tuple[str, ...]] = ("Flux3ModeTransformerBlock", "Flux3SingleTransformerBlock")

    def diffuse(
        self,
        conditions: Flux2KleinConditions,
        *,
        schedule: torch.Tensor,
        params: DiffusionSamplingParams,
        initial_latents: Optional[torch.Tensor] = None,
    ) -> LatentSegment:
        return super().diffuse(
            _trim_conditions(conditions), schedule=schedule, params=params, initial_latents=initial_latents
        )

    def replay(
        self,
        conditions: Flux2KleinConditions,
        *,
        segment: LatentSegment,
        params: DiffusionSamplingParams,
        step_indices: Optional[List[int]] = None,
    ) -> ReplayResult:
        return super().replay(_trim_conditions(conditions), segment=segment, params=params, step_indices=step_indices)

    def predict_noise_at_step(
        self,
        conditions: Flux2KleinConditions,
        *,
        sample: torch.Tensor,
        sigma: torch.Tensor,
        params: DiffusionSamplingParams,
    ) -> torch.Tensor:
        return super().predict_noise_at_step(_trim_conditions(conditions), sample=sample, sigma=sigma, params=params)


__all__ = ["Flux3KleinDiffusionStage", "Flux3KleinDiffusionStep"]
