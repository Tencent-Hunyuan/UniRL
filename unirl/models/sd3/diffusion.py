"""SD3 diffusion: typed params + per-step kernel + rollout-level stage."""

from __future__ import annotations

from contextlib import nullcontext
from typing import ClassVar, List, Optional, Set, Tuple

import torch

from unirl.models.types.batched_replay import BatchedStepReplayMixin
from unirl.models.types.diffusion import DiffusionStage, DiffusionStep, RolloutPredictionCache
from unirl.models.types.replay_result import ReplayResult
from unirl.sde.kernels import PostWindowDPMStrategy, StepStrategy
from unirl.types.sampling import DiffusionSamplingParams, compute_trajectory_positions
from unirl.types.segments.latent import LatentSegment
from unirl.utils.dtypes import parse_torch_dtype

from .bundle import SD3Bundle
from .conditions import SD3Conditions


class SD3DiffusionStep(DiffusionStep[SD3Bundle, SD3Conditions]):
    """Per-step SD3 denoising kernel — stateless."""

    def predict_noise(
        self,
        model: SD3Bundle,
        sample: torch.Tensor,
        sigma: torch.Tensor,
        conditions: SD3Conditions,
        *,
        guidance_scale: float,
    ) -> torch.Tensor:
        """Run SD3 transformer with CFG batched ``[uncond, cond]`` forward."""
        if conditions.text is None:
            raise ValueError("SD3DiffusionStep.predict_noise: conditions.text is None")
        text = conditions.text
        if text.embeds is None:
            raise ValueError("SD3DiffusionStep.predict_noise: conditions.text.embeds is None")
        dev = model.device
        sample = sample.to(dev)
        sigma = sigma.to(dev)
        prompt_embeds = text.embeds.to(dev)
        pooled_prompt_embeds = text.pooled.to(dev) if text.pooled is not None else None

        try:
            model_dtype = next(model.transformer.parameters()).dtype
        except StopIteration:
            model_dtype = sample.dtype
        sample = sample.to(dtype=model_dtype)
        prompt_embeds = prompt_embeds.to(dtype=model_dtype)
        if pooled_prompt_embeds is not None:
            pooled_prompt_embeds = pooled_prompt_embeds.to(dtype=model_dtype)

        batch_size = sample.shape[0]
        timestep = sigma * 1000.0
        if timestep.dim() == 0:
            timestep = timestep.expand(batch_size)
        elif timestep.shape[0] != batch_size:
            timestep = timestep.expand(batch_size)

        if guidance_scale > 1.0:
            neg = conditions.negative_text
            if neg is not None and neg.embeds is not None:
                negative_prompt_embeds = neg.embeds.to(dev)
                negative_pooled_prompt_embeds = neg.pooled.to(dev) if neg.pooled is not None else None
            else:
                negative_prompt_embeds = torch.zeros_like(prompt_embeds)
                negative_pooled_prompt_embeds = (
                    torch.zeros_like(pooled_prompt_embeds) if pooled_prompt_embeds is not None else None
                )

            if pooled_prompt_embeds is not None:
                pooled_batched = torch.cat([negative_pooled_prompt_embeds, pooled_prompt_embeds], dim=0)
            else:
                pooled_batched = None

            noise_pred = model.transformer(
                hidden_states=torch.cat([sample, sample], dim=0),
                encoder_hidden_states=torch.cat([negative_prompt_embeds, prompt_embeds], dim=0),
                timestep=torch.cat([timestep, timestep], dim=0),
                pooled_projections=pooled_batched,
                return_dict=False,
            )[0]
            noise_pred_uncond, noise_pred_cond = noise_pred.chunk(2, dim=0)
            return noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)

        return model.transformer(
            hidden_states=sample,
            encoder_hidden_states=prompt_embeds,
            timestep=timestep,
            pooled_projections=pooled_prompt_embeds,
            return_dict=False,
        )[0]

    def forward(
        self,
        *,
        strategy: StepStrategy,
        noise_pred: torch.Tensor,
        sample: torch.Tensor,
        sigma: torch.Tensor,
        sigma_next: torch.Tensor,
        prev_sample: Optional[torch.Tensor] = None,
        sigma_max: float = 0.99,
        eta: float = 1.0,
        step_index: int = 0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Run one SDE transition given a precomputed ``noise_pred``."""
        return strategy.denoise(
            noise_pred=noise_pred,
            sample=sample,
            sigma=sigma,
            sigma_next=sigma_next,
            eta=eta,
            prev_sample=prev_sample,
            sigma_max=sigma_max,
            step_index=step_index,
        )

    def step(
        self,
        model: SD3Bundle,
        conditions: SD3Conditions,
        *,
        strategy: StepStrategy,
        sample: torch.Tensor,
        sigma: torch.Tensor,
        sigma_next: torch.Tensor,
        guidance_scale: float,
        prev_sample: Optional[torch.Tensor] = None,
        sigma_max: float = 0.99,
        eta: float = 1.0,
        step_index: int = 0,
        prediction_cache: Optional[RolloutPredictionCache] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Run model forward + SDE transition. End-to-end one diffusion step."""
        noise_pred = self.predict_noise(model, sample, sigma, conditions, guidance_scale=guidance_scale)
        if prediction_cache is not None:
            prediction_cache.store(step_index, noise_pred)
        return self.forward(
            strategy=strategy,
            noise_pred=noise_pred,
            sample=sample,
            sigma=sigma,
            sigma_next=sigma_next,
            prev_sample=prev_sample,
            sigma_max=sigma_max,
            eta=eta,
            step_index=step_index,
        )

    def step_with_logp(
        self,
        model: SD3Bundle,
        conditions: SD3Conditions,
        *,
        strategy: StepStrategy,
        sample: torch.Tensor,
        sigma: torch.Tensor,
        sigma_next: torch.Tensor,
        guidance_scale: float,
        prev_sample: Optional[torch.Tensor] = None,
        sigma_max: float = 0.99,
        eta: float = 1.0,
        step_index: int = 0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Run model forward + SDE transition."""
        return self.step(
            model,
            conditions,
            strategy=strategy,
            sample=sample,
            sigma=sigma,
            sigma_next=sigma_next,
            guidance_scale=guidance_scale,
            prev_sample=prev_sample,
            sigma_max=sigma_max,
            eta=eta,
            step_index=step_index,
        )


class SD3DiffusionStage(BatchedStepReplayMixin, DiffusionStage[SD3Conditions]):
    """SD3 rollout-level diffusion stage."""

    supports_post_window_ode = True

    _no_split_modules: ClassVar[Tuple[str, ...]] = ("JointTransformerBlock",)

    def __init__(
        self,
        *,
        model: SD3Bundle,
        step: SD3DiffusionStep,
        strategy: StepStrategy,
        autocast_precision: str = "bf16",
        trajectory_precision: str = "fp16",
        logprob_precision: str = "fp32",
        vae_scale_factor: int = 8,
        latent_channels: int = 16,
        batch_replay_steps: bool = False,
    ) -> None:
        self.model = model
        self.step = step
        self.strategy = strategy
        self.autocast_dtype = parse_torch_dtype(autocast_precision, field_name="autocast_precision")
        self.trajectory_dtype = parse_torch_dtype(trajectory_precision, field_name="trajectory_precision")
        self.logprob_dtype = parse_torch_dtype(logprob_precision, field_name="logprob_precision")
        self.vae_scale_factor = vae_scale_factor
        self.latent_channels = latent_channels
        self.batch_replay_steps = batch_replay_steps

    def diffuse(
        self,
        conditions: SD3Conditions,
        *,
        schedule: torch.Tensor,
        params: DiffusionSamplingParams,
        initial_latents: Optional[torch.Tensor] = None,
    ) -> LatentSegment:
        """Run full SD3 sampling. Returns a ``LatentSegment``."""
        from unirl.sde.noise import generate_latents

        if conditions.text is None or conditions.text.embeds is None:
            raise ValueError("SD3DiffusionStage.diffuse: conditions.text.embeds is None")
        prompt_embeds = conditions.text.embeds
        device = prompt_embeds.device
        batch_size = int(prompt_embeds.shape[0])
        sde_set: Set[int] = set(int(i) for i in (params.sde_indices or []))
        sde_sorted: List[int] = sorted(sde_set)
        # A post-window ODE compresses the schedule after max(sde_indices); T counts its steps.
        post = params.post_window_ode if sde_set else None
        T = (
            int(params.num_inference_steps)
            if post is None
            else post.num_steps(params.num_inference_steps, sde_sorted[-1])
        )
        if int(schedule.shape[0]) != T + 1:
            raise ValueError(f"SD3DiffusionStage.diffuse: schedule length {schedule.shape[0]} != T+1={T + 1}")
        schedule = schedule.to(device)
        strategy = (
            self.strategy
            if post is None
            else PostWindowDPMStrategy(self.strategy, window_end=sde_sorted[-1], order=post.order)
        )
        strategy.init_schedule(schedule)

        latent_h = params.height // self.vae_scale_factor
        latent_w = params.width // self.vae_scale_factor
        expected_latent_shape = (self.latent_channels, latent_h, latent_w)
        if initial_latents is not None:
            if int(initial_latents.shape[0]) != batch_size:
                raise ValueError(
                    f"SD3DiffusionStage.diffuse: initial_latents.shape[0]="
                    f"{int(initial_latents.shape[0])} != batch_size={batch_size}."
                )
            if tuple(initial_latents.shape[1:]) != expected_latent_shape:
                raise ValueError(
                    f"SD3DiffusionStage.diffuse: initial_latents.shape[1:]="
                    f"{tuple(initial_latents.shape[1:])} != expected {expected_latent_shape} "
                    f"for height={params.height}, width={params.width}."
                )
            latents = initial_latents.to(device=device, dtype=self.trajectory_dtype)
        else:
            latents = generate_latents(
                batch_size=batch_size,
                latent_shape=expected_latent_shape,
                device=device,
                dtype=self.trajectory_dtype,
                init_same_noise=params.init_same_noise,
                samples_per_prompt=params.samples_per_prompt,
                noise_group_ids=params.noise_group_ids,
                base_seed=params.seed,
            )

        needed: Set[int] = set(compute_trajectory_positions(sde_set, T))
        needed.add(T)

        stored_pairs: List[Tuple[int, torch.Tensor]] = []
        if 0 in needed:
            stored_pairs.append((0, latents.detach().clone()))
        sde_logp_list: List[torch.Tensor] = []

        autocast_ctx = (
            torch.autocast("cuda", self.autocast_dtype)
            if device.type == "cuda" and self.autocast_dtype in (torch.float16, torch.bfloat16)
            else nullcontext()
        )
        sigma_max = schedule[1].float() if int(schedule.shape[0]) > 1 else torch.tensor(0.99)

        if params.cache_art_old_predictions and len(needed) != T + 1:
            raise ValueError(
                f"SD3DiffusionStage.diffuse: cache_art_old_predictions=True requires dense trajectory storage "
                f"(all {T + 1} positions), got {len(needed)}."
            )
        prediction_cache = RolloutPredictionCache(T) if params.cache_art_old_predictions else None
        for i in range(T):
            sigma = schedule[i].to(device)
            sigma_next = schedule[i + 1].to(device)
            step_eta = params.eta if i in sde_set else 0.0

            with torch.no_grad(), autocast_ctx:
                new_latents, log_prob, _ = self.step.step(
                    self.model,
                    conditions,
                    strategy=strategy,
                    sample=latents,
                    sigma=sigma,
                    sigma_next=sigma_next,
                    guidance_scale=params.guidance_scale,
                    eta=step_eta,
                    sigma_max=sigma_max,
                    step_index=i,
                    prediction_cache=prediction_cache,
                )
            latents = new_latents.to(dtype=self.trajectory_dtype)

            if (i + 1) in needed:
                stored_pairs.append((i + 1, latents.detach().clone()))

            if log_prob is not None:
                sde_logp_list.append(log_prob.to(dtype=self.logprob_dtype))

        positions_collected = [p for p, _ in stored_pairs]
        latents_stacked = torch.stack([t for _, t in stored_pairs], dim=1)

        sde_logp = torch.stack(sde_logp_list, dim=1) if sde_logp_list else None
        sde_indices_tensor = torch.tensor(sde_sorted, dtype=torch.long, device=device) if sde_sorted else None

        indices_tensor = torch.tensor(positions_collected, dtype=torch.long, device=device)

        return LatentSegment(
            latents=latents_stacked,
            art_old_predictions=prediction_cache.finish() if prediction_cache is not None else None,
            sigmas=schedule,
            indices=indices_tensor,
            sde_logp=sde_logp,
            sde_indices=sde_indices_tensor,
        )

    def replay(
        self,
        conditions: SD3Conditions,
        *,
        segment: LatentSegment,
        params: DiffusionSamplingParams,
        step_indices: Optional[List[int]] = None,
    ) -> ReplayResult:
        """Log-prob replay: ``log_probs [B, len(target)]``, ``prev_sample_means [B, len(target), C, H, W]``."""
        device = torch.device(self.model.device)
        autocast_ctx = (
            torch.autocast("cuda", self.autocast_dtype)
            if device.type == "cuda" and self.autocast_dtype in (torch.float16, torch.bfloat16)
            else nullcontext()
        )
        with autocast_ctx:
            return self.replay_steps(
                conditions,
                segment=segment,
                params=params,
                step_indices=step_indices,
                device=device,
            )

    def predict_noise_at_step(
        self,
        conditions: SD3Conditions,
        *,
        sample: torch.Tensor,
        sigma: torch.Tensor,
        params: DiffusionSamplingParams,
    ) -> torch.Tensor:
        """Single ``(xt, sigma)`` model forward — no scheduler iteration."""
        return self.step.predict_noise(
            self.model,
            sample,
            sigma,
            conditions,
            guidance_scale=params.guidance_scale,
        )

    def trainable_module(self) -> "torch.nn.Module":
        """Return the module the diffusion forward operates on."""
        return self.model.transformer


__all__ = ["SD3DiffusionStage", "SD3DiffusionStep"]
