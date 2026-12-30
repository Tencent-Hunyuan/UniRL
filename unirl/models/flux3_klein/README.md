# FLUX.3 Image Klein (Black Forest Labs) — text-to-image diffusion package

> **Where it fits:** one model package under [`unirl/models/`](../README.md). `Flux3KleinPipeline.generate`
> and `Flux3KleinDiffusionStage.replay` serve trainside text-to-image rollout and log-prob replay for
> `black-forest-labs/flux-3-image-klein-base`.

*The FLUX.2-klein SDE loop, VAE decode and conditions container, with a FLUX.3 transformer call and a
per-prompt Qwen3-VL text window.*

## What it is

`Flux3KleinDiffusionStep` subclasses `Flux2KleinDiffusionStep` and replaces only `predict_noise`;
`Flux3KleinDiffusionStage` subclasses `Flux2KleinDiffusionStage` and trims the text window before each
`diffuse` / `replay` / `predict_noise_at_step`. `Flux3KleinPipeline` subclasses `Flux2KleinPipeline` and
reuses its `generate`, `build_conditions` and `Flux2KleinVAEDecodeStage`: both models share
`AutoencoderKLFlux2` and the patchified `[B, 128, H/16, W/16]` latent. Conditions travel as
`Flux2KleinConditions`. The package owns no image-to-image path; a reference image raises
`NotImplementedError`.

The numerical target is the diffusers `Flux3ModularPipeline` at commit `f982295e`: shift 6.93, true
classifier-free guidance, text window capped at 8192 tokens.

## Recipe

[`flux3_klein_trainside`](../../../examples/diffusion/flux3_klein/flux3_klein_trainside.yaml) trains a
rank-32 LoRA with FlowGRPO and PickScore: 512², 10 steps, CFG 3.5, three SDE steps drawn from the
first half of the schedule. The RL hyperparameters mirror
[`flux2_klein_trainside`](../../../examples/diffusion/flux2_klein/flux2_klein_trainside.yaml) and are
smoke-tested on FLUX.3, not tuned. Four things differ because the model requires them: shift 6.93 with
CFG 3.5, `rollout.forward_batch_size` and `eval_samples_per_prompt` equal to
`sampling.samples_per_prompt`, `backend.fsdp_cfg` with `param_dtype: bf16`, `master_dtype: fp32` and
`cast_forward_inputs: false`, and the LoRA rank, alpha and targets from the diffusers FLUX.3 LoRA
training example, with `exclude_modules` as the regex string.

## Gotchas

- **One forward batch must hold one prompt.** The text encoder pads each prompt to its own window,
  `ceil(tokens / 80) * 80`, and the transformer takes no attention mask, so image tokens attend to the
  window padding and the window length changes the output. Rows with different windows cannot share a
  forward; padding them to a common length silently changes the image. `Flux3KleinDiffusionStage`
  raises `ValueError` on a mixed batch. Recipes set the rollout `forward_batch_size` and
  `eval_samples_per_prompt` to `sampling.samples_per_prompt`, so every chunk is one prompt on every rank.
- **`TextEmbedCondition.attn_mask` marks the window, not the real tokens.** `TextEmbedCondition.concat`
  zero-pads shorter rows when prompts of different windows meet in one `Part`; the stage drops that
  padding by `attn_mask` with one host sync per `diffuse` / `replay` call. Passing the tokenizer's
  attention mask instead would trim the window padding the model was trained with.
- **Padding `position_ids` are passed explicitly as 1.** Qwen3-VL derives them differently across
  `transformers` versions (1 in 4.57, 0 in 5.x) and FLUX.3 reads the padded positions, so
  `Flux3KleinTextEmbedStage` mirrors diffusers and does not rely on the default.
- **True CFG runs two transformer forwards.** The empty negative prompt has an 80-token window, which
  differs from most prompts, so conditional and unconditional rows cannot be batched together.
  `guidance_scale > 1` without `negative_text` raises; `build_conditions` supplies `""`.
- **CFG is on only for `guidance_scale > 1`,** the convention of every UniRL diffusion pipeline, where
  recipes write `0.0` or `1.0` for "conditional only". diffusers' guider turns CFG off only at exactly
  1, so a scale in `(0, 1)` or `0.0` means something different there.
- **bf16 parity with diffusers depends on three precision choices.** Measured at 1024², 50 steps
  against diffusers `f982295e`; fp32 weights match it to 4e-5 on the final latents with a bit-identical
  first velocity. With bf16 weights:
  - `autocast_precision: bf16` (default, needed when FSDP keeps fp32 parameters) also lowers the ops
    diffusers runs in fp32 and moves the first velocity by 4e-3. `autocast_precision: fp32` disables
    autocast and makes the velocity bit-identical.
  - `trajectory_precision: bf16` (default) rounds the latent after every step as diffusers does;
    `fp32` drifts about 17x further from it over 50 steps.
  - The remaining 2.5% drift on the final latents comes from the diffusers scheduler: its 0-dim fp32
    `dt` multiplies a bf16 velocity in bf16, which rounds `dt` by up to 0.4%. UniRL keeps `dt` in
    fp32. Reproducing that rounding gives a bit-identical step, so the gap is not a UniRL error.
- **The checkpoint has no `scheduler/` folder and no `model_index.json`.** `build_schedule_policy`
  returns `FlowMatchSchedulePolicy.static_only(shift)` from the config, and `Flux3KleinBundle` loads
  each component by subfolder; the tokenizer and processor live in `text_encoder/`.
- **diffusers and the BFL reference repo disagree on defaults.** diffusers uses shift 6.93 and guidance
  3.5; `black-forest-labs/flux-3-image-klein` `Pipeline.generate` defaults to `alpha=16.0` and guidance
  4.0 (its example JSON files record 3.5). This package follows diffusers; both values are config
  (`shift`, `sampling.guidance_scale`).
- **VAE decode runs in fp32 end to end.** The bundle loads the VAE in fp32 and the reused
  `Flux2KleinVAEDecodeStage` casts latents to fp32. diffusers de-normalises the latents with the BN
  statistics at the latent dtype before casting to the VAE, so with bf16 latents its image differs
  from ours by about 1e-3; with fp32 latents the decode is bit-identical.
- **`transformer_flux3.py` is vendored** because UniRL pins diffusers 0.40.0 and
  `Flux3Transformer2DModel` ships in 0.42.0. Only its 9 import lines differ from upstream
  ([`vendor/VENDOR_COMMIT.txt`](vendor/VENDOR_COMMIT.txt)). DELETE-WHEN: the diffusers pin reaches
  0.42.0.
- **Exclude the unused `mode_blocks.image_cond` LoRA targets with a regex string.** The official
  target list (`to_q`, `to_k`, `to_v`, `to_out.0`, `ff.linear_in`, `ff.linear_out`) also matches the
  reference-image blocks, which text-to-image never runs. `exclude_modules: ".*image_cond.*"` removes
  them; the list form `["mode_blocks.image_cond"]` is a suffix match and silently excludes nothing.
- **FSDP must not cast block inputs.** With `cast_forward_inputs: true`, FSDP2 casts the fp32 RoPE
  cos/sin tensors entering each block to `param_dtype`. With `param_dtype: bf16` and
  `cast_forward_inputs: false`, FSDP replay is bit-identical to the unwrapped pipeline (A100, 512²).
  `param_dtype: fp32` keeps an fp32 copy of the frozen bf16 base (5.5 B parameters, 21 GiB) alive
  through each update. The recipe peaks at 55 GiB allocated per card (H100, three SDE steps).
