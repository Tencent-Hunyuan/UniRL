# MiniMax-H3 block training

> **Where it fits:** joint video/audio rollout and replay. In: text conditions and noisy latents.
> Out: video/audio transitions. Full map: [models](../README.md).

## How it works

`full_finetune_blocks: true` trains the original weights of `transformer_blocks` (32.3B trainable parameters across 50 `MiniMaxH3TransformerBlock`s, 600 tensors).
The text refiner, input/output projections and timestep modules remain frozen (38 peripheral tensors).
Text encoding and both VAEs stay frozen. The default `false` preserves existing LoRA construction.

`minimax_h3_t2va_trainside_blocks` inherits Flow-GRPO settings from `minimax_h3_t2va_trainside`, removes LoRA, bounds replay graph residency with `algorithm.timestep_chunk_size: 1`, and sets `backend.fsdp_cfg.checkpoint_format: dcp` across `num_devices: 16` (`2×8` GPUs).

## Gotchas

- **Diffusers floor (`diffusers>=0.40.0`) and 2-D `timestep_indices` adapter (`_compat.py`).**
  `MiniMaxH3Transformer3DModel`, `AutoencoderKLMiniMaxH3`, `AutoencoderKLMiniMaxH3Audio`, and the layout helpers under `diffusers.modular_pipelines.minimax_h3` come directly from `diffusers>=0.40.0`. Upstream `MiniMaxH3Transformer3DModel.forward` only accepts 1-D `(seq_len,)` `timestep_indices` via `index_select`; `enable_batched_timestep_indices()` leaves the 1-D path untouched and adds a signature-fingerprinted 2-D `(batch_size, seq_len)` branch so `batch_replay_steps: true` can batch multiple SDE steps in one forward (`DELETE-WHEN`: upstream `MiniMaxH3Transformer3DModel.forward` natively accepts 2-D `[B, seq_len]` `timestep_indices`). Re-verify `_compat.py` against upstream if `_require_signature` raises on a `diffusers` upgrade.
- **Block training is not whole-transformer training.** Report the frozen peripheral weights
  and trainable parameter count when comparing against LoRA.
- **The original mixed precision layout is retained.** Keep `root_wrap: false` and
  `cast_forward_inputs: false`; frozen timestep and projection modules remain outside FSDP sharding while the parameterless root wrap shares a single FSDP communication context across all 50 blocks so `fp32` reduce-scatter buffers are recycled during backward.
- **Bound replay residency and use DCP checkpoints.** Set `algorithm.timestep_chunk_size: 1` so replay does not hold all 10 SDE steps in one autograd graph concurrently, and keep `backend.fsdp_cfg.checkpoint_format: dcp` (`torch` gathers 32.3B weights and `fp32` AdamW states onto rank 0).
- **Validated hardware envelope (256x384, 124 frames, 10 CPSSDE steps, Torch 2.13 + cu130).**
  - `2×8` (`16` GPUs): steady-state peaks at `55.74 GiB` allocated (`58.06 GiB` reserved) with `activation_offload: false` and `54.99 GiB` allocated (`57.71 GiB` reserved) with `activation_offload: true`, fitting both `2×8 H20 (95 GiB)` and `2×8 H100/A100 (80 GiB)`; 16-rank `dcp` save (`275 GB`) and resume are verified, and all 600 trainable tensors maintain finite non-zero gradients above `adam_epsilon: 1e-12` (median RMS `5.1e-9`).
  - `1×8` (`8` GPUs): single-node `1×8 H20 (95 GiB)` completes all 10 SDE steps at `92.56 GiB` allocated (`93.60 GiB` reserved) when `backend.fsdp_cfg.activation_offload: true` is enabled; `1×8 80 GiB` nodes do not fit sharded `bf16` weights + `fp32` master/grad/AdamW states plus activations without CPU optimizer offload.
- **Keyframe condition rows travel from rollout to replay; they are never recomputed.**
  `MiniMaxH3KeyframeCondition.rows` holds the fp32 rows noised at rollout, and
  `MiniMaxH3DiffusionStep.predict_noise` prepends exactly those in `generate`, `replay` and
  `predict_noise_at_step`. diffusers 0.40.0 and vLLM-Omni 0.28 differ in condition noise and
  second-keyframe resize, so rows recomputed on the train side silently break the replay log-prob ratio.
- **Condition rows run at the target video timestep.** `row_timestep_plan` gives them `1 - sigma`; the
  released model runs them at `max(1 - sigma, 0.999)`. Until #391 step 2 lands, the transformer is told the
  keyframe rows are as noisy as the target, so an fl2va rollout is not the released model's FL2VA conditioning
  and no recipe may enable fl2va. `DELETE-WHEN:` #391 step 2 lands.
- **A batch with `keyframes` needs an entry for every sample.** A t2va sample's entry is anchors `()`,
  `torch.empty(0, 96)` fp32 rows and all-text tags, which `build_layout` turns into exactly the t2va layout.
  A producer emits an entry for every sample or for none; `MiniMaxH3Conditions` rejects a `keyframes` sample
  count that differs from `text`, and `Batch.concat` (#582) rejects a `Part.conditions` merge in which a
  non-empty sample lacks the `keyframes` key, which would otherwise shift every later sample onto the next
  sample's entry.
- **`text_token_tags` stay on the CPU as unpadded layout metadata.** Training input alignment moves keyframe
  rows to the model device and keeps the tags on the host for replay and NFT. `trim_text_padding` must run
  before `build_layout`, which checks the tag length against the trimmed text.
