# Types

> **Where it fits:** cross-cutting data contract layer — shared by `data`,
> `rollout`, `reward`, `algorithms`, `models`, `train`, `trainer`, and `distributed`.
> Full map: [`../README.md`](../README.md).

*Typed, value-oriented containers that flow end-to-end through the rollout → reward → advantage → train loop without cross-layer dict conventions.*

## What it is

`unirl.types` owns the framework's shared data schemas and nothing else — no
models, engines, trainers, or distributed RPCs. The package breaks into six
contract groups:

- **Lineage ([`sample.py`](sample.py), [`sample_id.py`](sample_id.py)):** `Sample`
  (ordered `parts: list[Part]`), `Part` (one input or generated slice), `Turn`
  (role-tagged conditioning view), and hierarchical sample-ID path grammar
  (`prompt-0/0`).
- **Primitives & media ([`primitives.py`](primitives.py), [`media.py`](media.py), [`media_preview.py`](media_preview.py)):**
  modality containers (`Texts`, `Images`, `Videos`, `Audios`), sparse URI-backed
  `MediaRef` / `MediaRefs` for multimodal prompt inputs, and wandb-agnostic
  `MediaPreview`.
- **Segments ([`segments/`](segments/)):** training-ready Structure-of-Arrays
  rollout records — `LatentSegment` (diffusion trajectories, sigmas, SDE step
  indices/log-probs) and `TextSegment` (packed 1-D token arrays with sequence
  offsets and `loss_mask`).
- **Conditions ([`conditions/`](conditions/)):** encoded replay inputs stored on a
  generated `Part.conditions` (`TextEmbedCondition`, `TextTokenCondition`,
  `ImageLatentCondition`, `ImageEmbedCondition`, `FusedMultimodalCondition`).
- **Sampling & objective vocabulary ([`sampling.py`](sampling.py), [`noise_recipe.py`](noise_recipe.py), [`loss_agg.py`](loss_agg.py)):**
  `DiffusionSamplingParams`, `ARSamplingParams`, engine-agnostic initial-noise
  `NoiseRecipe`, and stdlib-only `LossAggMode`.
- **Scoring ([`reward.py`](reward.py), [`advantages.py`](advantages.py)):**
  `RewardRequest` / `RewardResponse` and GRPO / GAE advantage helpers
  (`finite_mean_std`, `compute_gae_advantages`, `scatter_terminal_rewards`).

## Why it exists

Depending on deployment placement, rollout and training either share workers
(`trainside` and `colocate`) or run in distinct Ray worker pools (`separate`),
with reward scoring running either colocated or on a separate pool/service across
heterogeneous engines (`trainside`, `sglang`, `vllm_omni`, `fastvideo`). Putting a
single typed endomorphism (`Sample -> Sample`) and SoA segment/condition containers
in a leaf package keeps every consumer aligned across `concat`, `slice`, `select`,
and RPC transport without circular imports.

## How it works

- **Rollout is an endomorphism (`Sample -> Sample`).** Ordinary engine requests
  build `Sample.request(Part.input(...))` and call `.fork(branch, sampling_params=...)`
  to append an empty generated shell (`Part.is_gen` is `sampling_params is not None`),
  and the engine returns a new `Sample` with the frontier filled via
  `sample.with_filled_frontier(...)` / `part.fill(...)`. Agentic requests instead
  submit input-only `Sample`s without pre-forking; `ToolAgentHarness` forks each
  turn inside the environment loop.
- **Lineage lives in `Part.sample_ids`.** Each fork appends a numeric child segment
  (`prompt-0` → `prompt-0/0`). `Part.group_ids` derives immediate-parent sibling
  groups, `Sample.root_group_ids(part_index)` derives root-prompt groups, and
  `Sample.root_metadata(part_index)` aligns root-prompt metadata to any descendant.
- **Conditioning stays on ancestors; replay tensors stay on the generated part.**
  Raw inputs live on ancestor `Part.primitives` and are projected onto the frontier
  by `Sample.conditioning()`, `turns()`, `text_conditioning()`, and
  `vision_conditioning()`. Encoded replay inputs live on the generated
  `Part.conditions`.
- **Multi-turn and composed rollouts chain parts.** Composed AR→diffusion appends
  one `.fork(...)` per stage; agentic environments append branch-1 observation
  inputs with `Sample.observe(...)` (default role `"tool"`, no sampling params).
- **Zero-torch vocabulary.** `loss_agg.py` uses only the Python standard library so
  lightweight config/recipe validators can parse `LossAggMode` without importing
  `torch`.

**Extending it:** add a new `Condition` or `Segment` subclass under `conditions/`
or `segments/`. Both base classes inherit `unirl.distributed.tensor.batch.Batch`,
which already implements `concat`, `slice`, and `select` from each field's
declared batch kind; declare the fields on the dataclass and override a container
method only for custom packing or alignment invariants.

## Gotchas

- **`fork`, `fill`, `observe`, `with_parts`, and `with_filled_frontier` return new objects.**
  None of them mutate in place; dropping the return value silently discards the
  stage or filled outputs.
- **Do not repeat ancestor prompts or images when forking.** `Sample.conditioning()`
  and `turns()` reconstruct frontier-aligned ancestors from `Part.sample_ids`;
  duplicating them across parts bloats RPC payloads and breaks lineage alignment.
- **`gen_part(ParamsType)` requires uniqueness.** `gen_part`, `gen_part_index`, and
  `gen_part_or_none` raise when more than one generated `Part` shares `ParamsType`.
  Generation paths should call `frontier_gen_part(ParamsType)`; multi-turn
  trajectories with repeated stages must iterate `sample.gen_parts()` or address
  explicit indices.
- **URI prompt media uses `Part.primitives["media"]` (`MediaRefs`), not decoded modality keys.**
  `Sample.prompt_media_refs()` inspects only the root input part (`parts[0]`);
  `MultimodalRLDataSource` attaches prompt `MediaRefs` on an input child part, so
  rollout adapters (such as `unirl.rollout.engine.vllm_omni.adapters.qwen3_omni`)
  read prompt media via `Sample.turns()`. Decoded `Images` / `Videos` keys are for
  condition media tensors (`role="condition"`; `MultimodalRLDataSource` accepts audio
  only as prompt `MediaRefs` and rejects `(audio, condition)`).
  `unirl.models.qwen3_omni.media.build_omni_messages` rejects decoded tensors on
  Omni prompts.
- **`Sample` validates `Part.sample_ids` eagerly.** Blank, non-string, or duplicate
  sample IDs raise at construction; use `Sample.map_sample_ids` when rewriting IDs
  so the whole lineage tree is revalidated together.
- **`branch` in `fork(branch, ...)` is explicit.** It is not inferred from
  `sampling_params.samples_per_prompt`; pass the exact fan-out you want for that
  stage.
