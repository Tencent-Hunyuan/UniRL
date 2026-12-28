# Algorithms

> **Where it fits:** the loss half of the *train* step —
> rollout → reward → advantage → **train** → sync. In: a track with advantages
> (supervised / teacher-anchored algorithms opt out via `requires_advantages = False`).
> Out: gradients on the model (the optimizer step in `../train` consumes them).
> Full map: [`../README.md`](../README.md).

<div align="center">
  <img src="../../assets/algorithm-contract-new.png" alt="UniRL algorithm contract: a StageAlgorithm combines new_logp from replay, the frozen pi_old anchor, and advantages into a loss (four interchangeable families: GRPO, FlowDPPO, DRPO, and DiffusionNFT as the ratio-free exception), and declares knobs — requires_ema_rollout, supports_multi_update, anchor_fields/recomputes_anchor — that reconfigure the sampler and train stack around it" width="100%">
</div>

*A `StageAlgorithm` is two things: a **loss combine** (`stage.replay → new_logp`, mixed with the frozen **π_old** anchor and advantages — four interchangeable families) and a few **declared knobs** (`requires_ema_rollout`, `supports_multi_update`, `anchor_fields`/`recomputes_anchor`) that reconfigure the sampler and the train loop around it.*

## What it is

`unirl.algorithms` is the train-side loss half of the framework. Each algorithm is
a `StageAlgorithm` that takes a rollout track with advantages already attached,
replays the stage at the current weights, computes a policy-gradient loss, and
calls `backward()`. It owns the loss math and nothing else — no optimizer, no
model, no data.

## Why it exists

The four objectives need *different things from the rest of the train step*, and
`StageAlgorithm` is where that divergence is declared without forking the trainer.
Two class attributes drive the surrounding machinery: `requires_ema_rollout` tells
the sampler whether to roll out under EMA weights (DiffusionNFT sets it `True`; GRPO keeps it
`False` so rollout and replay share weights and the step-1 ratio is exactly 1), and
`supports_multi_update` tells `TrainStack` whether one rollout may be split into N
optimizer steps (it *raises* if a `False` algorithm meets `num_updates_per_batch > 1`).
The π_old anchor geometry is *not* centralized here — the algorithm only declares
`anchor_fields` / `recomputes_anchor`; `TrainStack` does the per-slice recompute.
So this module keeps four rollout/update **contracts** selectable at the loss node,
not just three-tensor arithmetic.

## How it works

- **The loop.** The trainer builds one algorithm per track and hands it to a
  `TrainStack`. Per rollout the stack runs `prepare_segment` once (freeze the π_old
  anchor), then `num_updates_per_batch` optimizer steps over disjoint mini-batches,
  each a micro-batch loop of `compute_loss_and_backward`.
- **`compute_loss_and_backward` is pure ratio/quadratic/distillation/SFT math.**
  Replay-based RL/OPD objectives delegate the trajectory forward — CFG batching,
  noise prediction, SDE stepping — to `stage.replay(...)` and read the replay
  outputs their objective needs (`new_logp` for ratio/policy-gradient families,
  plus `values` in `PPO`, and `prev_sample_means` for `FlowDPPO`, `DiffusionOPD`,
  and `BagelFlowUniGRPO`'s RatioNorm; `BagelFlowUniGRPO` additionally calls
  `predict_velocity_at` for policy/reference velocity MSE when `mse_weight > 0`).
  Direct noise/velocity objectives bypass replay entirely (`DiffusionNFT`,
  `DiffusionART`, and `FlowMatchSFT` call `predict_noise_at_step`;
  `Cosmos3JointFlowMatchSFT` calls `predict_velocity`). The implemented modules:
  - *Policy-ratio / clipped RL:* `flowgrpo.py` (`FlowGRPO`), `bagel_flow_unigrpo.py`
    (`BagelFlowUniGRPO`, FlowGRPO + velocity-MSE regularization), `grpo.py` (`GRPO`),
    `gspo.py` (`GSPO`, sequence-level ratio clipping), `ppo.py` (`PPO`, per-token
    GAE with clipped value head).
  - *Divergence-regularized / masked RL:* `flowdppo.py` (`FlowDPPO`, Gaussian-KL
    masking), `dppo.py` (`DPPO`), `cppo.py` (`CPPO`, cumulative prefix divergence),
    `drpo.py` (`DRPO`, token-adaptive SPO quadratic).
  - *Forward-process / regression RL:* `diffusionnft.py` (`DiffusionNFT`, dual-adapter
    reconstruction MSE), `diffusionart.py` (`DiffusionART`, aggregation-first frozen-target
    velocity regression; see section below).
  - *On-policy distillation (`requires_advantages = False`):* `diffusionopd.py`
    (`DiffusionOPD`, per-step Gaussian KL against domain-selected frozen teacher LoRA
    adapters), `aropd.py` (`AROPD`, gap-weighted stop-gradient reverse-KL over student
    sampled tokens against a frozen-LoRA teacher; Qwen3 and Qwen2.5-VL recipes).
  - *Supervised fine-tuning (`requires_advantages = False`):* `sft.py` (`SFT`,
    `FlowMatchSFT`), `cosmos3_sft.py` (`Cosmos3JointFlowMatchSFT`, joint video/action
    flow matching).
- **The anchor contract — the subtle part.** bf16 forwards are batch-shape
  sensitive, so a π_old anchor computed at a different geometry than `new_logp`
  drifts the on-policy ratio off 1 (and FlowDPPO's KL off 0). Algorithms just declare
  `anchor_fields` (which segment fields to freeze) and `recomputes_anchor`
  (whether `prepare_segment` replays); `TrainStack` then recomputes the anchor over
  the *exact same* mini/micro slices it will train on. No hardcoded field names.
- **Variants are recipes, not classes.** DanceGRPO and MixGRPO are `FlowGRPO`
  with a different SDE strategy or a windowed index scheduler. Add a class only when
  the loss math itself changes.

**Extending it:** a new diffusion loss subclasses `StageAlgorithm`, calls
`stage.replay(...)`, computes a per-element loss, and `(loss * loss_scale).backward()`;
if it needs multi-update, set `anchor_fields` and `supports_multi_update = True` and
declare `recomputes_anchor` when `prepare_segment` must follow the planned micro
geometry (see `FlowGRPO`). A new AR loss mirrors `GRPO` (early-return on an empty
segment, expand advantages per token), keeping `supports_multi_update = False`.

## Gotchas

- **`old_logp_source: rollout` with a replay-only engine** — a separate-worker
  SGLang rollout emits no per-step `sde_logp`, so the `rollout` source raises in
  `prepare_segment`. Use `replay` (the cost is one extra `torch.no_grad` replay).
- **`timestep_chunk_size` bounds replay graph residency** — set it and
  `FlowGRPO` / `FlowDPPO` replay and backward SDE steps in slices of that size,
  each scaled by `len(chunk)/S` so the summed gradient matches the default
  single backward (DiffusionNFT's `iter_scale` pattern; the optimizer boundary
  stays with `TrainStack`). `prepare_segment` slices replay anchors with the
  same chunks so `batch_replay_steps: true` plus `timestep_chunk_size: k`
  evaluates `[k * B]` batches identically in anchor and training passes. `None`
  (default) keeps the current behavior, whose resident graph grows with S even
  at `micro_batch_size: 1`. Each extra backward adds a reduce-scatter, and bf16
  autocast accumulation differs from the single backward (matches in fp32).
- **`num_updates_per_batch > 1` on DiffusionNFT** raises in `TrainStack.__init__` — DiffusionNFT keeps
  the default `supports_multi_update = False`. Multi-update algorithms freeze their
  declared anchors: `FlowGRPO`/`FlowDPPO` prepare `sde_logp`; `GRPO` always reuses
  the rollout log-prob, while DPPO/CPPO/DRPO do so under `old_logp_source: rollout`
  and recompute it over the planned training micros under `replay`.
- **FlowDPPO isn't fully on-policy under `rollout`** — it always replays `sde_means`
  (KL = 0) but keeps the engine's `sde_logp`, so its ratio isn't pinned to 1. Use
  `replay` to also pin the ratio.
- **`params` must reuse the rollout `guidance_scale`/`eta`/`shift`** — single-track
  recipes bind `params: ${sampling}`; composed recipes bind the sub-block (e.g.
  `${sampling.diffusion}`). A mismatch silently skews log-probs.
- **DiffusionOPD's ODE recipes keep `sampling.eta` vanishing-but-nonzero** (e.g. `1e-6`,
  so `stage.replay` still emits log-probs) **with `add_kl_coefficient=false`**. Never pair a
  near-zero `eta` with `add_kl_coefficient=true` — the KL divides by a transition std that
  scales with `eta` (the algorithm raises at init on `eta == 0`, but cannot judge "too small").
- **AR `loss_agg_mode` is one of `token-mean` | `seq-mean-token-mean` | `seq-mean-token-sum-norm`**
  (`unirl.types.loss_agg.LossAggMode`; anything else raises at `__init__`). `token-mean` is the
  DP-global token mean of one update and requires `sp_size: 1`; the `seq-mean-*` modes average
  per-sequence values. `loss_mask`-inactive tokens never enter a denominator, and a fully-masked
  sequence still counts as one sequence that contributes 0. GSPO is sequence-level and takes no
  `loss_agg_mode`. `TrainStack` and the `UnifiedModelTrainStack` AR track share the resolution
  (`StageAlgorithm.loss_units` → `train/stack/loss_scale.py`); `train/README.md` Gotchas define
  "one update" per stack (an accumulation window averages its parts) and the zero-token behaviour.
- **`DiffusionTeacherProvider` contract, lifecycle, and isolation** — `DiffusionOPD`
  delegates teacher replay to a `DiffusionTeacherProvider`. Replay always runs under
  `torch.no_grad()` and returns detached means `[B, S', *latent]`, never leaking teacher
  gradients or entering the student optimizer/checkpoint (`assert_isolation`).
  `FullModelTeacherProvider` provides explicit device placement and CPU offload/wake
  management (`offload_to_cpu: true`); its `teardown_on_failure` contract ensures any
  associated remote role or pinned GPU memory is cleaned up if replay raises.
- **Full-model teacher ownership** — pass an independently constructed teacher
  `stage` (which may own `stage.model` or `stage.bundle`), a teacher `model`/bundle
  to bind to a shallow copy of a non-bundle student stage, or both with `model is
  stage_model`. Explicit mismatches fail before freezing or moving parameters.
  `_teacher_module()` resolves `stage.trainable_module()` first (falling back to
  `model` / `model.transformer`) for freezing, isolation, and device placement.
  Bundle-backed stages require an explicit teacher `stage` (auto-copying a student
  bundle stage is rejected); when `stage.model` holds a `.transformer` wrapper, a
  bare transformer is likewise rejected rather than wrapped with missing attributes.
  Placement manages the replay transformer, not auxiliary encoders/decoders.
  D3 targets synchronous same-family SD3.5-M teachers; Wan2.1 / other-family
  end-to-end validation remains D4 work.
- **GRPO score centering needs the sampler top-k head end to end** —
  set the actual generation config's `logprob_top_k > 0` so the engine stores per-token `center_ids`/`center_log_probs`
  (`[total_tokens, K]`) on the `TextSegment`, and use a stage with `supports_center_replay=True`
  (`Qwen3ARStage` and text-only `Qwen3_5ARStage`; other AR stages raise at algorithm construction). It also requires
  `old_logp_source: rollout`: the centering mass is the sampler distribution `q`, so a replay-sourced
  anchor would mix two different `q` definitions (token weight vs head mass) and silently break the
  drift cancellation. `score_centering_is: ppo` (GRPO default) reuses `clip_range`/`clip_range_high`
  as the IS band `[1-clip_range, 1+clip_range_high]` with outside=`drop` and the reference dual-clip
  `3.0` for negative advantages; `none` is vanilla centering (`w=1`). GSPO has no score-centering option
  until its sequence weighting is independently validated. The tail
  term `alpha*E_p[log p]` is omitted from the loss value — it is fully stop-gradient with zero
  gradient, so only the reported loss differs from the reference `losses.py` form, never the update.
  On direct vLLM, `logprob_top_k` additionally needs `rollout.config.engine_kwargs.max_logprobs >= logprob_top_k`
  (the default is 20; `-1` disables the cap). Candidate capture requires a positive temperature, `0 < top_p <= 1`, and
  no sampling top-k or vLLM `ignore_eos`. SGLang candidate capture additionally requires `temperature=1` and
  `top_p=1`; direct vLLM rejects temperatures that vLLM normalizes (below `0.01` in pinned v0.28.0). Forbidden-token bias is rejected except for the two
  Qwen3.5 placeholders with SGLang's `qwen3_5_text` adapter, which matches the replay mask;
  its score-centering path is text-only, requires `temperature=1`, and assumes SGLang applies logit bias before returning
  log-probs (checked against 0.5.19). GRPO centering requires
  `sampling_temperature > 0` equal to the rollout temperature (it defaults to the `ARSamplingParams` default when unset). Only
  direct vLLM supports `top_p < 1`: its `processed_logprobs` returns the
  truncated-then-renormalized sampling distribution, and centering keeps the head-plus-trainer-tail
  approximation (the truncated support is *not* replayed exactly). SGLang plain logprobs and the
  local `Qwen3ARStep` sampler report pre-truncation probabilities, so `top_p < 1` with
  `logprob_top_k > 0` is unsupported there and requires `top_p = 1`. Validate the deployed vLLM
  version (pinned `0.28.0`) before relying on `processed_logprobs` semantics; real training remains
  unverified. Qwen3.5 score centering is limited to direct SGLang with the `qwen3_5_text` adapter and its exact
  placeholder mask. `AgenticTrainer` reads per-turn sampling from `rollout.config.episode_sampling`, so that
  field's `logprob_top_k` must be positive and `top_k <= 0`; SGLang inner engines also require `top_p=1`, while
  direct vLLM applies its `engine_kwargs.max_logprobs` cap. Agentic centering requires
  `sampling.temperature`, `rollout.config.episode_sampling.temperature`, and
  `algorithm.sampling_temperature` to equal `1.0`; unset values default to `1.0`.
  Qwen3.5 examples: [dense](../../examples/ar/qwen3_5_grpo_score_centering_9b_base_dapo_sglang.yaml) and
  [MoE](../../examples/ar/qwen3_5_moe_grpo_score_centering_35b_a3b_base_dapo_sglang.yaml).
- **GRPO REINFORCE is opt-in** — `reinforce: true` uses `-advantage * log_prob` without PPO clipping or
  importance weights. With `score_centering: true`, set `score_centering_is: none`. The default
  `reinforce: false` preserves the existing PPO and score-centering paths. Reusing rollout data after
  policy updates or sampling with a different policy makes the unweighted estimate off-policy.
- **AR `sampling_temperature` must equal the rollout `sampling.temperature`** —
  `ARStage.replay` rescales logits by it (`log_softmax(logits / T)`) to match SGLang's
  distribution; when unset it silently falls back to the `ARSamplingParams` default,
  *not* the request Sample's actual temperature, biasing every ratio with no raise. Watch
  `rollout_replay_logp_absdiff_mean` — it should be ~0 on an on-policy step.
- **AROPD is a policy gradient, not token KD** — the OPD objective is
  `max_θ E_{a~π_θ}[log π_T(a)]` over the *student's own* sampled tokens.
  `loss = −Σ sg(teacher_logp − new_logp)·new_logp / Σmask` implements its
  score-function estimator plus the entropy term `∇H(π_θ)`, i.e. per-token
  reverse-KL descent (a per-token factorization, not the exact gradient of
  sequence-level `KL(π_θ‖π_T)`, which weights each token by the reward-to-go).
  Backpropping `mean(new_logp − teacher_logp)` instead has gradient
  `mean(∇log π_θ)` — zero in expectation, and the gap's sign never enters. The
  gap's student side is `new_logp.detach()` — current weights at the teacher
  anchor's micro geometry — so the advantage carries no rollout↔replay drift;
  `segment.log_probs` only feeds the `rollout_replay_*` gauges. `gap_clamp`
  (default 10) is an elementwise, grouping-invariant bound that biases the
  estimator when it clips (`gap_clipped_tokens` / `gap_active_tokens` — the ratio
  of the two aggregated counters is the true token fraction); the gap
  metrics report raw unclamped nats, so `teacher_gap_abs_mean` may exceed it.
- **DiffusionNFT's `ref_deviation_coef > 0` anchors to the LoRA-disabled base, not the EMA shadow** — the
  shadow tracks the policy by construction, so anchoring to it would bound no drift. The reference
  is a third `predict_noise_at_step` per trained timestep, on top of the trainable and shadow ones;
  it runs under `no_grad` and needs no backward (~+24% train phase rather than +50%), and under
  `train_timestep_mode: all` it is paid once per timestep in the K-loop. That wall-clock number is
  not the whole cost — the penalty competes with the reward gradient, so at equal step count a
  `ref_deviation_coef > 0` run settles at a lower proxy reward than a `ref_deviation_coef = 0` one; budget steps for that
  rather than reading the trade off the timing alone. `ref_deviation_coef=0` returns a `None` reference before
  any of that, so it stays bit-identical to a build without the term.
- **`ref_prediction_deviation` is the raw mean-difference², not the σ-normalized KL** — the metric
  is named for what it measures rather than for `ref_deviation_coef`, which weighs it: the penalty is
  `((new_pred - ref_pred)**2).mean()`, the same formula as the neighbouring `prediction_deviation`
  with the anchor swapped from the EMA shadow to the LoRA-disabled base, so the two share a scale
  and can be read side by side as drift-from-shadow against drift-from-base. DiffusionNFT trains on
  a freshly noised `xt` rather than the rollout trajectory, so it has no `stage.replay` step indices
  to hand `transition_sigma`. `segment.sigmas` is present (`train_timestep_mode: all` requires it)
  and so is `t_batch`, so a time weight is available if one is ever wanted; what is absent is the SDE
  transition std itself, because every NFT recipe runs `eta: 0.0` and that std vanishes with `eta` —
  the same trap the DiffusionOPD bullet above raises on. That leaves the `add_kl_coefficient=false`
  variant minus the `/2`, so the number is **not** comparable to FlowGRPO/FlowDPPO's `kl_ref_mean`, which carries
  `gaussian_kl_div`'s `/(2σ²)`. Measuring on the prediction rather than the reconstructed `x0`
  drops the `t²` Jacobian of `xt - t*pred`, spreading pressure uniformly over trained timesteps
  instead of `t²`-weighting it — the magnitude still moves with `t` (training lower timesteps raises
  it several-fold).
- **`adv_std_saturate` is how many advantage σ map to `r = 0` or `1`** — write `C` for the value and
  `q = clamp(adv, ±C)/C ∈ [-1, 1]` so `r = 0.5 + q/2`. Then `total` splits exactly into
  `(C/2)·mean(pos_loss + neg_loss)/β` plus `(C/2)·mean(q · (pos_loss − neg_loss))/β`. Both halves
  carry the same `C/2`, so `total = policy_loss * adv_std_saturate` is a **pure gain**: it cancels the
  `1/C` inside `q` and leaves the objective's shape untouched, and the learning rate absorbs it. The
  `/β` is a gain as well — the raw NFT gradient scales linearly in `β` (grad-norm/β is constant over
  `β = 0.05 … 1.0`), so dividing by it makes the step β-independent. Raising `C` shrinks `E|q|`
  (0.63 at `C=1` versus 0.16 at `C=5`) and the signal-to-symmetric ratio falls to 0.29x across that
  range. It is a first-class RL knob, not a safety clip.
- **`adv_std_saturate: 5.0` de-contrasts ~3.4x against the paper's parameterization** — DiffusionNFT
  (arXiv:2509.16117, Alg. 1) uses `r = 0.5 + 0.5·clip(r_norm / Z_c, -1, 1)` with `Z_c` "some
  normalizing factor, which could take the form of a global reward std", and its loss carries **no**
  outer scale. UniRL's advantages already arrive std-normalized (`Part.compute_advantages(normalize=
  True)` ⇒ `(reward − group_mean)/(group_std + eps)`), so `adv_std_saturate` divides a z-score by another
  5 and `r` spans only `[0.066, 0.966]` rather than saturating at 0 and 1. Consequence when porting
  coefficients: the policy term carries an overall `adv_std_saturate/β` gain that the upstream objective
  does not — 50x at the H3 recipe's `β=0.1`, `adv_std_saturate=5` — so `ref_deviation_coef` is **not** on
  the same scale as verl-omni's `ref_kl_coef`. Check that factor before copying a value across.
  (verl-omni documents its own knob as a "prediction-space reference MSE regularizer", the same
  reading of the quantity this file takes above.)
- **The reference penalty is uninformative while the adapter delta is sub-ULP** — both operands come
  straight out of a bf16 forward, and standard LoRA init (`B=0`) starts the delta at exactly zero.
  Below roughly 2 bf16 ULP (RMS delta ≲ 0.01 against O(1) predictions) the difference is mostly
  quantization noise: measured gradient-direction cosine against the fp32 answer is 0.52 at RMS
  1e-3 and 0.97 at 1e-2. At the deviations these runs actually reach (0.008 → 0.057, i.e. 23 → 61
  ULP) bf16 costs nothing measurable — 1.00x error, cosine 0.9999 — so the term is sound once the
  adapter has moved, and merely inert before that. Upcasting inside the penalty does not change
  this: the operands are already rounded when the forward returns them. DiffusionOPD's
  `fp32 before squaring` is not the same situation — it upcasts scheduler-computed
  `prev_sample_means`, not raw network output.

## DiffusionART

`diffusionart.DiffusionART` uses ODE rollouts (`eta: 0`, `guidance_scale: 1`),
plain LoRA without EMA, and exactly two disjoint optimizer updates per rollout.
Set `stack.num_updates_per_batch: 2` and `weight_sync_interval: 1` for scalar and pairwise ART.
Each new rollout must sample the current policy so the first update can reuse its prediction as the rollout reference. Every
visited state plus the final endpoint must be present in `LatentSegment`;
sparse trajectories, packed latents, and joint audio/video predictions raise.
The stack calls `validate_part` once on the full shard before any anchor
forward and exchanges validation failures so all ranks fail together; numeric schedule and dense-index checks belong there. Anchor and
training micros repeat metadata-only shape checks without device scalar reads.
Standalone callers must invoke `validate_part(part)` before `prepare_segment` and `prepare_part`
and keep the shared schedule/indices unchanged throughout that rollout.
SD3 and the dense HunyuanVideo/Wan stages share the same prediction interface.

Video recipes preserve their FlowGRPO baseline's model, LoRA, batch geometry,
reward, resolution, frame count, and optimizer. They change the algorithm,
select every ODE state, and set `eta: 0`; the reference mask still uses nu 0.8.

| Recipe | GPUs | LoRA rank / alpha | Video dimensions | Rollout steps | Train microbatch |
|---|---:|---:|---|---:|---:|
| [`hunyuan_video10_t2v_art_trainside`](../../examples/diffusion/hunyuan_video10/hunyuan_video10_t2v_art_trainside.yaml) | 8 | 64 / 256 | 1280 × 720, 5 frames | 10 | 1 |
| [`hunyuan_video10_t2v_art_sglang`](../../examples/diffusion/hunyuan_video10/hunyuan_video10_t2v_art_sglang.yaml) | 8 | 64 / 256 | 1280 × 720, 5 frames | 10 | 1 |
| [`wan21_i2v_art`](../../examples/diffusion/wan21/wan21_i2v_art.yaml) | 8 | 64 / 128 | 1280 × 720, 9 frames | 14 | 1 |

Set `PRETRAINED_MODEL` and `DATA_PATH` before using
`bash examples/run_experiment_single_node.sh diffusion/hunyuan_video10/hunyuan_video10_t2v_art_trainside`.
Wan I2V requires a dataset with input-image conditioning, as in `wan21_i2v`.
The 8-GPU Wan ART recipe enables activation checkpointing. With checkpointing disabled,
the 720p run exhausted device memory during training before its first optimizer update.
SGLang uses the baseline's merged-LoRA weight sync and populated training
conditions. It uses the train-side fallback described below.
These dimensions are frame counts, not video durations in seconds.

`prepare_part` groups scalar advantages by sample lineage, using the same
parent layer as `Part.compute_advantages`.
The group size must match `params.samples_per_prompt`. Train workers exchange
sample metadata and compute intact groups locally. For groups spanning DP shards,
they reduce centered endpoint and reward moments in FP64. SP/TP replicas count
once per sample. Each optimizer update receives half of each prompt's samples,
and each DP rank has the same number of rows in both updates. This requires an
even group size and an even local row count.

Guidance is the per-prompt reward/endpoint covariance divided by its RMS.
The precision guard compares the covariance norm to the product of the centered
endpoint and reward norms scaled by the input precision. Unresolved groups have
zero guidance. Scalar SD3 uses the default `restore_zero_signal: false`; these
rows contribute zero loss, and a globally inactive rollout skips both optimizer
steps. The HunyuanVideo and Wan recipes use `restore_zero_signal: true`: rows
with zero guidance regress to their frozen old velocity and both optimizer
windows run even when every group has zero guidance.

Pairwise winner, loser and tie labels enter the same full-group covariance.
Only winners and losers receive the resulting direction. If any rank has a
decisive comparison, tied rows regress toward their frozen old velocity. An entirely
tied rollout skips both optimizer steps. All modes use the original row
denominator and agree across ranks on whether to run backward.

Both updates use velocities from the rollout policy. Native SD3, HunyuanVideo
and Wan ART recipes cache scheduler-input velocities during rollout in host memory
(`cache_art_old_predictions: true`) and reuse them on both updates. Engines
without this field use the first update's own detached velocity there and
replay only the second update's microbatches before the first optimizer step. Training
transfers cached velocities to the device per microbatch. Metrics are transferred together
after the microbatch's backward passes. Skipped disjoint updates do not advance
the checkpointed optimizer counter.
Both prediction passes keep the transformer in training mode, including during
the stack's eval-mode anchor hook, and temporarily disable only PyTorch dropout
modules. This preserves training-gated activation checkpointing and prevents
dropout from introducing artificial drift; every module's previous mode is
restored after backward. Stateful BatchNorm stages raise, and custom stochastic
prediction paths are unsupported.

UniRL predicts epsilon minus x0, so the regression target is **old minus
guidance**. Loss is sigma times the mean squared velocity residual, averaged
over every original row and timestep; masked rows remain in the denominator.
The correction mask drops a row when reference Gaussian KL is at least
`kl_mask_threshold` (default `1e-5`) and drift dotted with the remaining target
residual is positive. It uses `FlowSDEStrategy` reference noise `reference_nu`
(default `0.8`), independently of rollout eta. At sigma one the reference
standard deviation is nu and the velocity coefficient is the step size;
elsewhere they are `nu * sqrt(sigma / (1-sigma) * h)` and
`h * (1 + nu**2/2)`. This deliberately differs from the rollout scheduler's
`sigma_max` fallback. `timestep_chunk_size` (default one) bounds replay graphs
and never changes anchor microbatch geometry. Metrics report mask fraction,
zero-signal fraction, prediction drift, and reference KL.
