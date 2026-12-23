# Trainer

> **Where it fits:** the orchestration hub — the conductor that builds the workers
> and drives the whole loop: **rollout → reward → advantage → train → sync**. In: a
> composed Hydra recipe (from an entrypoint). Out: a trained model. It is the one
> place that wires every other module together. Full map: [`../README.md`](../README.md)
> (the loop it drives is the [runtime data-flow diagram](../README.md#runtime-data-flow)).

## What it is

`unirl/trainer/` holds the driver-side trainers for diffusion, autoregressive,
supervised fine-tuning, prompt-enhancement, unified-model, ReFL, asynchronous,
and agentic runs. They
subclass `BaseTrainer` directly or through a domain trainer. A trainer places the
rollout and train workers on GPUs, builds the rollout engine / reward service /
train stack(s) / weight-sync handler, and runs the optimizer loop over them. It
owns **placement and sequencing** — and nothing else: the loss math is
`../algorithms`, the optimizer is `../train`, sampling is `../rollout`, and
scoring is `../reward`.

## Why it exists

Every other module is deliberately blind to the rest — `rollout` doesn't know
`reward`, an algorithm doesn't know which engine sampled. Something has to wire them
into one loop and decide *where each runs*. That is the trainer. Keeping the wiring
in one per-domain class is what lets the loop body stay ~10 lines and every module
stay swappable by `_target_`.

## How it works

- **`BaseTrainer`** (`base.py`) owns the `DevicePool` (built from the top-level cfg:
  `num_devices` / `transport_kind` + the optional TransferQueue bootstrap) and the
  optional rank-0 wandb logger. Subclasses get the configured pool for free.
- **Build phase** (`__init__`). The trainer builds the remote graph in a
  `placement(...)` scope, threading **one shared bundle** into both consumers —
  `bundle → pipeline(bundle) → backend(bundle) → reward → algorithm → stack` — then
  the rollout engine. This shared-bundle injection is the [models contract](../models/README.md):
  replay reads the exact weights training updates. Layout decides the topology:
  `colocate` builds train + rollout as siblings on one slab; `separate` opens two
  disjoint `placement` slabs and runs a one-time cross-slab handshake for weight sync.
- **The Sample-native loop** (`train_step`) is the conductor sequence, one
  rollout per call: `wake_up` → (sync weights, if due) →
  `rollout.generate(sample)` → (if configured) `score_and_attach(reward, sample)` →
  (if required) `part.compute_advantages(...)` → drop reward-only decoded media →
  `stack.train_track(...)`. On synchronous `ARTrainer`, `requires_advantages=False`
  algorithms (supervised / teacher-anchored, e.g. the planned AR OPD) may omit the
  `reward:` block; a configured reward is retained for monitoring only. The driver
  builds a request `Sample` whose Parts
  preserve prompt lineage and carry sampling parameters. A single-stage stack
  receives the trainable frontier `Part`; `UnifiedModelTrainStack` receives the
  whole `Sample` so AR and image Parts are sharded by the same prompt trees.
  `AgenticTrainer` uses a manager to collect `List[Sample]` groups of
  variable-depth trajectories, scores valid terminal answers, assigns each
  trajectory's advantage to all generated turns, and concatenates those turn
  Parts for training. (ReFL — which differentiates
  directly through decoded media and uses no rollout Samples or advantages —
  lives outside core as `experimental/refl`.)
- **Diffusion residency is one choice per role, not per phase.** `train_resident`,
  `rollout_resident` and `reward_resident` each say whether that role keeps its
  weights on the GPU while it is idle; only weights move, never a role's process.
  Synchronous defaults (`true`/`false`/`true`) reproduce the historical behaviour.
  Async defaults (`true`/`true`/`true`) keep its dedicated rollout slab resident;
  direct `AsyncDiffusionTrainer` construction and the async entry point use the
  same policy. `ResidencyPlanner`
  turns a phase's needs into transitions and issues only the ones that change
  something, so a reward phase inherits an already-parked trainer instead of
  re-offloading it, and the trainer returns once per optimizer step rather than
  once per rollout. Roles that do not share the slab — a reward behind
  `reward_fraction`, or the trainer behind `layout: separate` or a trainside
  rollout — are not tracked, so nothing moves memory the active role could not
  use — and asking to park one of them is rejected rather than ignored. The
  startup rejections are: `train_resident=false` where there is nothing to park
  (`layout: separate`, or a trainside rollout, whose generation reads the very
  weights that would go), with a full-weight sync whose single `sync()` reads the
  trainer and loads the rollout in one call, or with EMA/DiffusionNFT plus an
  external colocated rollout (unvalidated against `backend.ema` state); and under
  `AsyncDiffusionTrainer`, `reward_resident=false` (async scoring runs outside
  `_reward_phase()`) and `rollout_resident=false` (the engine owns a dedicated slab
  and is never idle, so parking it at an evaluation or checkpoint boundary would
  sleep an engine the loop is about to use).

  Both the optimizer step and checkpointing consume the trainer, so it is made
  resident before each; the checkpoint one sits behind
  `maybe_save_checkpoint`'s own due-or-not predicate, so a window that evaluates
  without saving keeps the trainer parked. A LoRA sync holds its extracted adapter
  past the push and until the next optimizer step, so an accumulate window and an
  eval's later chunks reuse it instead of onloading the trainer to read weights
  that cannot have changed. A no-sync eval preserves an unpinned rollout while
  scoring between chunks because sleeping engines such as SGLang would discard
  the adapter that the caller deliberately did not repush. A pinned rollout
  (`rollout_resident: true`) is not
  slept even when generation raises: the policy says its weights stay put, and the
  caller that set it owns the peak.

The current trainer surface is:

| Trainer | Training shape | What's distinctive |
|---|---|---|
| `DiffusionTrainer` | one diffusion `Part` → one `TrainStack` | Reference diffusion loop; supports trainside or dedicated rollout, optional separate reward GPUs, FSDP offload, and DiffusionNFT's EMA-adapter rollout. |
| `ARTrainer` | one AR `Part` → one `TrainStack` | Text or multimodal AR rollout with group/global advantage normalization and optional token-balanced DP shards. |
| `SFTTrainer` | dataset records → one standalone training `Part` | Reuses the RL TrainStack without rollout, reward, or advantages; owns exact epoch/cursor resume and full-set evaluation. |
| `AsyncARTrainer` | FIFO AR generation batch → one `TrainStack` | Separate train/rollout slabs with resident generation and optimizer-update versioning. The trainer refills immediately after collection so the manager's existing dispatch thread overlaps the next generation with scoring and training, then quiesces before weight sync, eval, or checkpoint. |
| `AsyncDiffusionTrainer` | FIFO diffusion generation batch → one `TrainStack` | The same update-versioned manager loop for DiT. Requires `max_inflight=1` and resolves and scores each intact batch before launching its replacement, so cross-slab transfer never queues behind fresh generation. |
| `PETrainer` | `ar` + `diffusion` Parts → two `TrainStack`s | Composed prompt-rewrite/image rollout; image rewards propagate to AR rewrites. `freeze_llm=true` trains and checkpoints diffusion only; `freeze_diffusion=true` trains and checkpoints the rewriter only. The request may carry one source image per prompt, passed to the rewriter and the editor. |
| `UnifiedModelTrainer` | whole `Sample` → one `UnifiedModelTrainStack` | AR and image losses accumulate into shared-backbone optimizer steps while prompt-tree lineage remains intact during DP scatter. |
| `AgenticTrainer` | variable-depth `List[Sample]` → concatenated turn `Part` | Colocated barrier multi-turn tool use. It syncs every step, waits for complete groups, scores terminal answers through `RewardService`, and excludes failed trajectories. Overflow trajectories are scored like completed ones; `mask_overflow_loss=true` keeps them in the group baseline but drops their gradient. |

All async variants use the driver-local `RolloutManager`. Batch trainers provide
one launcher per engine slot and submit individual prompt trees; the agentic
trainer submits individual trajectories and lets the manager assemble root groups.
`weight_sync_interval` counts consumed rollout batches between publications;
`stack.num_updates_per_batch` counts optimizer updates within each batch. They
are independent; `(weight_sync_interval - 1) * num_updates_per_batch` is the
maximum accepted update-version lag.
Async batch trainers own optimizer progress, publication cadence, hard boundaries,
scoring order, and training policy directly. The manager owns published rollout
state and applies its configured filter against the trainer-supplied current
version. The barrier-only `AgenticTrainer` does not expose tail, staleness, or
cross-step buffering policies.

**Agentic group metrics drop failed trajectories.** Failed trajectories have a
NaN reward and are left out of the logged rollout `Sample`, so
`rollout/group_count` counts only groups with at least one finite reward.
`rollout/zero_std_group_ratio` divides by `rollout/group_count`, but a group
with one finite reward is never zero-std, so such groups dilute the ratio. The
keys below count every group collected for the step, failed ones included:

| Key | Value |
|---|---|
| `rollout/agent/rollout_groups` | Groups collected this step; the denominator for the two keys below. Equals `batch_size`: the barrier manager has no rollout filter and returns exactly `batch_size` groups. |
| `rollout/agent/no_finite_reward_groups` | Groups whose trajectories all failed. Excluded from `rollout/group_count`. |
| `rollout/agent/single_finite_reward_groups` | Groups with exactly one finite reward. Counted in `rollout/group_count`, never zero-std, and their advantage is 0. |

`(no_finite_reward_groups + single_finite_reward_groups + zero_std_group_count) / rollout_groups`
is the fraction of groups with fewer than two finite rewards or a finite-reward
population std of at most `1e-8`.
`zero_std_group_count` is absent when every trajectory failed; count it as 0.

**Extending it:** a new domain is a new `<Domain>Trainer(BaseTrainer)` that builds its
remotes inside a `placement(...)` scope and implements `train_step` + `train`; the
matching `../train_<domain>.py` entrypoint composes the recipe and calls it.

## Run supervised fine-tuning

The SFT path swaps the loop's producer: no rollout engine, no reward, no weight
sync. A manifest feeds `SFTTrainer`, which reuses the RL consumer side
(bundle → pipeline → backend → stack) verbatim; only the producer changes —
`track_builder` turns dataset records into a standalone training `Part` on the
workers, and the algorithm is anchor-free (`requires_advantages=False`):
token cross-entropy (`SFT`) for text / VLM / agent, flow-matching on latents
(`FlowMatchSFT`, Cosmos's `Cosmos3JointFlowMatchSFT`) for T2I / video. Entrypoint:
[`unirl/train_sft.py`](../train_sft.py); builder contracts in
[`train/sft/README.md`](../train/sft/README.md).

SFT recipes read local JSONL manifests, not HF dataset ids. The
[manifest guide](../../datasets/sft_manifests/README.md) owns the converters,
row schemas, and the prepare → launch commands. `SFT_DATA` is required;
`SFT_EVAL_DATA` enables validation. Sibling recipes in `examples/sft/` cover
LoRA, VLM, agent-trajectory, T2I, and video — same entrypoint, a different
`track_builder` and manifest modality.

### What runs each step

`SupervisedDataSource` on the driver yields a batch of records (epoch-aware
cursor, seeded shuffle, optional prefetch); `track_builder.build` turns them into
a training `Part` on the workers; `TrainStack.train_track` takes one optimizer
step on that loss.

Two geometry constraints, enforced in `SFTTrainer.__init__`:
`stack.num_updates_per_batch` must be `1` — step, eval, checkpoint, and resume
accounting each count one optimizer update per dataset batch — and `batch_size`
must be divisible by the train world size (`dp`).

Evaluation iterates the full validation set in bounded batches (a partial final
batch is padded to a `dp` multiple with zero-weight rows) and reports a weighted
mean loss; it never moves the training cursor.

### Save and resume

SFT saves on the generic cadence and in the generic formats from
[Checkpointing](#checkpointing). Each `checkpoint-<step>/` additionally carries
`sft_data_state.json`: the dataset cursor (`epoch`, `position`, `seed`,
`shuffle`) and the train manifest's SHA-256 fingerprint.

```bash
# Resume from an existing checkpoint-200. num_steps stays the TOTAL budget;
# ++ works whether or not the recipe defines the key.
SFT_DATA=data/sft_alpaca/train.jsonl SFT_EVAL_DATA=data/sft_alpaca/val.jsonl \
  ENTRY=train_sft bash examples/run_experiment_single_node.sh sft/qwen3_sft \
  ++num_steps=400 ++save_interval=100 \
  ++save_dir=checkpoints/qwen3_sft \
  ++load_dir=checkpoints/qwen3_sft/checkpoint-200
```

Resume restores model / optimizer / scheduler from the backend checkpoint and
the dataset cursor from `sft_data_state.json` (written on the same cadence as
the checkpoints, atomically). The cursor is not a serialized sampler: the
shuffle order is replayed deterministically from `seed` + `epoch`, and
`position` indexes into that replayed order. Two guards refuse a mismatched
resume rather than silently training on different data: the manifest
fingerprint (a changed `train.jsonl` raises) and the `(seed, shuffle)` pair. A
legacy checkpoint without `sft_data_state.json` falls back to fast-forwarding
`start_step` batches through the seeded order, with a warning.

## Run async AR or async diffusion training

The async paths disaggregate the loop: training and the rollout engine each
own a **slab** — a disjoint `placement` scope over a subset of the GPU pool,
split by `train_fraction` — instead of time-sharing each GPU. Both are FIFO batch
trainers driven by one shared loop ([`async_rollout.py`](async_rollout.py)); how
each overlaps generation is in the trainer table under [How it works](#how-it-works).

| Path | Entrypoint | Default recipe | Engine · sync |
| --- | --- | --- | --- |
| Async AR | [`unirl/train_async_ar.py`](../train_async_ar.py) | [`ar/qwen3_grpo_4b_base_dapo_sglang_async`](../../examples/ar/qwen3_grpo_4b_base_dapo_sglang_async.yaml) | SGLang · `NCCLWeightSync` (full dense) |
| Async diffusion | [`unirl/train_async_diffusion.py`](../train_async_diffusion.py) | [`diffusion/bagel/bagel_vllmomni_async`](../../examples/diffusion/bagel/bagel_vllmomni_async.yaml) | vLLM-Omni · `RemoteLoraWeightSync` |

Launch lines and required env vars are in
[`examples/README.md · Running a recipe`](../../examples/README.md#running-a-recipe);
each async recipe's header comment also carries a small-pool launch line.

### The shared lifecycle

The **train version** counts committed optimizer updates, the **published
version** is the train version the engine serves, and every generated `Part` is
stamped with the **output version** it was generated under (all logged under
`rollout/async/*`: `staleness_updates` measures `train_version - output_version`
before the batch's optimizer updates, while `train_version`, `publish_lag`, and
`batches_since_sync` are recorded after training, before weight
synchronization).
Admission is bounded by `max_inflight` batch-equivalents globally and
`per_worker_inflight` prompt trees per rollout worker, and every launch is
clipped to the lag budget from [How it works](#how-it-works) and to the next
hard boundary. Async AR may raise the batch-side budget with
`buffer_max_staleness` (in batches; must stay `>= weight_sync_interval - 1`);
async diffusion fixes it at `weight_sync_interval - 1`.

Publication fires once `weight_sync_interval` batches are trained, or earlier
at an eval/save boundary, and quiesces the manager first
([rollout Gotchas](../rollout/README.md#gotchas)). Before publishing, the trainer
batch-aligns the carry so a publication never splits one training batch across
behavior-policy versions: if any carried prompt has started, the whole carry
finishes under the old weights; otherwise only the prefix needed to top the
ready buffer up to a whole batch finishes, and the rest is resubmitted after
publication. **Hard boundaries** — every `eval_interval`, every
`save_interval`, and the final rollout — admit no carry, and each raises if
work remains after quiescing.

### Async manager metrics

With scalar logging enabled, async AR/DiT emits `rollout/async/*` on the one-based
`rollout/step` axis. Agentic does not emit these keys. Manager tasks map to prompts;
groups retain their logical unit. See [manager semantics](../rollout/README.md#manager-telemetry).

| Snapshot | Sampling point |
|---|---|
| `pre_sync` | After training, before any due quiesce/publication. |
| `step_end` | After required publication/carry handling and any final-empty check. Metrics are logged before eval/save. |

| Keys relative to `rollout/async/` | Value / unit |
|---|---|
| `capacity_prompts` | `pool.capacity_tasks`, in prompts. |
| `pre_sync_{queued,launch_reserved,running,completed_unrouted}_prompts`, `step_end_queued_prompts` | Pool state, in prompts. |
| `{pre_sync,step_end}_ready_groups` | Ready logical groups. |
| `{pre_sync,step_end}_max_ready_lag_updates` | `train_version - oldest_ready_output_version`, in optimizer updates. Omitted without a ready version. `pre_sync` can exceed the budget before filtering against the new version. |
| `pre_sync_slot_occupancy` | `(running + reserved) / capacity`. Instantaneous scheduler occupancy, not GPU utilization. |
| `{launched,completed,carried,finished}_prompts_delta`, `dropped_groups_delta` | Manager event deltas since the previous successful drain. May include prefetched work. |
| `admitted_prompts_delta`, `carry_resubmitted_prompts_delta` | This step's successful new admissions and post-publication carry resubmissions, in prompts. |
| `admission_{collect,refill}_{capacity,freshness,boundary}_headroom_prompts` | Non-negative capacity, batch-based freshness, and eval/save/final budgets, in prompts. Their minimum is admitted. Sampled before collection and at refill. |

### Variant constraints

| Constraint | Async AR | Async diffusion |
| --- | --- | --- |
| Algorithm | must require advantages — teacher-anchored or supervised objectives are rejected; use the synchronous `ARTrainer` | no extra check beyond the sync diffusion path |
| `reward:` block | required (reward-free AR training is sync-only) | required: every batch is scored at reap time, outside `_reward_phase()`. Not checked at startup, so a missing block fails on the first batch |
| `sync:` block | required, and must be `NCCLWeightSync` — full dense weights cross the slab | required (the BAGEL default pushes LoRA via `RemoteLoraWeightSync`) |
| Engine | dedicated engine (vLLM/SGLang) on the rollout slab; the trainside direct-sampling engine cannot live cross-slab | dedicated engine (vLLM-Omni — the BAGEL default — or SGLang diffusion); trainside is rejected |
| Geometry / inflight | `train_fraction * num_devices` integral; `batch_size * samples_per_prompt` divisible by the train-slab size | all of the AR geometry rules, plus `layout: separate` and `max_inflight = 1` are enforced |

### Resume

`load_dir` restores the backend checkpoint; the restored **optimizer step
count becomes the train version**; the deterministic input stream fast-forwards
`start_rollout` batches; and a forced, empty-manager publication pushes the
restored weights into the freshly started engine before the first batch
(startup eval, when enabled, runs after that sync). Checkpoint formats and
budget semantics are the generic ones in [Checkpointing](#checkpointing).

## Checkpointing

Available for the single-backend trainers (including diffusion, AR, SFT, unified-model,
ReFL, async, and agentic training) and for every trained side of `PETrainer`. A
single-backend checkpoint bundles model state (`save_mode=auto`: LoRA-only when
LoRA is active, otherwise full; `save_mode=full`: the whole model state;
`save_mode=adapter`: LoRA keys only), optimizer and scheduler state, the step
counters (`step`, `optimizer_step_count`), and the LoRA config (rank / alpha /
target_modules / exclude_modules — export tooling reads its scaling and module
selection from it).

The default backend `checkpoint_format=torch` gathers full state to distributed
rank 0 and writes `<save_dir>/checkpoint-<step>/checkpoint.pt`. Setting the
relevant backend's `fsdp_cfg.checkpoint_format=dcp` writes reshardable DCP
shards plus `metadata.pt` under the checkpoint directory; each rank reads and
writes its own shard. For example, PE configures the AR and diffusion backends
independently, while ReFL uses `policy.fsdp_cfg`. Load auto-detects either
on-disk format.

With `checkpoint_format=dcp`, `checkpoint_async=true` stages the snapshot and
flushes shards in the background. The next save/load drains the prior future,
and every trainer drains the final save before worker teardown.

PE checkpoints use one checkpoint directory per trained side:
`<save_dir>/checkpoint-<step>/diffusion/` unless `freeze_diffusion=true` and,
unless `freeze_llm=true`, `<save_dir>/checkpoint-<step>/ar/`. Each side uses its backend's selected format.
The driver-owned `trainer_state.json` remains at the common
`checkpoint-<step>/` level. A normal PE save writes every trained side at the
same rollout step; resume expects those sibling directories together.

Save and load are collectives. In the default torch format every rank
participates in gather/broadcast and distributed rank 0 writes the file; in DCP
format every rank writes and reads its shard.

Agentic checkpoints are written only at an idle rollout barrier. Resume restores
the trainable model, optimizer, scheduler, and counters; the next step starts a
fresh complete rollout batch after synchronizing the restored weights.

**Multi-node**: `save_dir` / `load_dir` must live on storage mounted on every
node — the same contract the recipes already place on `PRETRAINED_MODEL` and
data paths. A rank that cannot see the checkpoint fails fast on every rank at
load (instead of stranding the others in the broadcast until the NCCL timeout).

**Meta-init caveat**: full checkpoints in the default torch format reject
never-materialized parameters. Use `checkpoint_format=dcp` for meta-init bundles
such as HI3 80B; DCP requires trainable parameters to be materialized but may
drop frozen auxiliary parameters that remain on meta.

Driven by top-level config keys, read by the entrypoints and forwarded to
`train(...)`:

| Key | Default | Meaning |
| --- | --- | --- |
| `save_interval` | `0` | Save every N rollouts (and on the last); `0` disables saving. |
| `save_dir` | `./checkpoints` | Output folder for `checkpoint-<step>/`, resolved on the driver (with Hydra's legacy chdir the default lands in the run output dir). |
| `save_mode` | `auto` (`adapter` for ReFL; `full` for Async AR) | `auto` = LoRA-only when LoRA is active, otherwise full; `full` = whole model state; `adapter` = LoRA keys only (the frozen base reloads from the pretrained snapshot on resume). |
| `load_dir` | unset | A checkpoint dir to restore and resume from; unset trains fresh. |

Recipes may expose these keys already. When a recipe does not, append them with
Hydra's `+` syntax.
The whole lifecycle — train with saves, resume, fold the LoRA into the base and
export to Hugging Face, share:

```bash
# 1. Train, saving LoRA-only checkpoints every 200 rollouts
bash examples/run_experiment_single_node.sh diffusion/sd3/sd3_trainside \
    num_rollouts=500 \
    +save_interval=200 +save_dir=/ckpts/sd3_run +save_mode=adapter

# 2. Resume (after a preemption, or to extend the budget). num_rollouts is the
#    TOTAL budget (here: rollouts 400..999); the same save_dir is fine —
#    checkpoint numbering continues, and the wandb run reattaches.
bash examples/run_experiment_single_node.sh diffusion/sd3/sd3_trainside \
    num_rollouts=1000 \
    +load_dir=/ckpts/sd3_run/checkpoint-400 \
    +save_interval=200 +save_dir=/ckpts/sd3_run +save_mode=adapter

# 3a. Export a merged model: fold the LoRA into the base weights (scaling from
#     the checkpoint's recorded lora_config) and write a standard save_pretrained folder
python -m unirl.tools.export_full \
    --checkpoint /ckpts/sd3_run/checkpoint-1000 \
    --base stabilityai/stable-diffusion-3.5-medium --subfolder transformer \
    --output /ckpts/sd3_run/hf-1000

# 3b. Or export a PEFT adapter artifact (adapter_model.safetensors +
#     adapter_config.json) for LoRA-aware loaders
python -m unirl.tools.export_adapter \
    --checkpoint /ckpts/sd3_run/checkpoint-1000 \
    --base stabilityai/stable-diffusion-3.5-medium \
    --output /ckpts/sd3_run/adapter-1000

# 4. Share / use the merged model or adapter folder
hf upload <user>/<repo> /ckpts/sd3_run/hf-1000
#   transformer = AutoModel.from_pretrained("<user>/<repo>", torch_dtype=torch.bfloat16)
#   pipe = StableDiffusion3Pipeline.from_pretrained(base, transformer=transformer)
```

`load_dir` restores model/optimizer/scheduler (plus the optimizer-step counter,
so EMA decay schedules continue) and resumes the loop from the saved step.
Synchronous Sample-based trainers continue `training_progress` and
driver-authored x_T scheduling, fast-forward a deterministically seeded data
stream, and force the restored weights into a freshly started rollout engine
when needed. On resume, the synchronous diffusion trainer advances the built-in
`MultimodalRLDataSource` one prompt batch per completed rollout without
decoding its condition images or videos. Other data sources advance through
`get_samples` for each completed rollout.
Async AR/diffusion resume reads the backend optimizer count as the
train version, fast-forwards the deterministic input stream to the saved
rollout step, and syncs those restored weights into the fresh engine.
`AgenticTrainer` uses the same backend optimizer count for its next published
rollout version and fast-forwards one input batch per completed step. ReFL does
not currently fast-forward its data source.

The W&B run also continues: driver-written `trainer_state.json` at the
checkpoint root carries the run id and `train/` step axis. For PE this file is
in the common parent above the `ar/` and `diffusion/` side checkpoints.

### Offline TensorBoard scalars

Install the `tensorboard` extra alongside your training dependencies. To write
event files with W&B disabled, add these overrides to a training command:

```bash
++logging.tensorboard_dir=/path/to/runs/my-run ++logging.report_to_wandb=false
```

Open the curves with `tensorboard --logdir /path/to/runs`. The driver writes
the existing numeric metrics, including per-update loss and learning rate.
Rollout rewards and timings use the rollout step, and evaluation uses the step
supplied by the trainer (see [Evaluation cadence](#evaluation-cadence)).
Media stays with W&B. You can enable both destinations for the same run.

To append to a run, use the same absolute directory. For RL runs the next
optimizer update uses the counter from `trainer_state.json` plus one (the
counter starts at zero if the file is missing). If the directory already has
events from beyond the checkpoint, choose a fresh directory for the replay.

### Export to Hugging Face format

The checkpoint directory is a raw training artifact (PEFT-injected names and
optimizer state), not a release artifact. The offline checkpoint toolset lives in
`unirl/tools/` (the runtime counterpart for engine weight sync is
`unirl/utils/peft_merge.py`): `export_full` folds the LoRA delta into the base
weights and writes a standard `save_pretrained` folder; `export_adapter`
extracts a single adapter into a PEFT adapter folder.

Works with both checkpoint flavors: `save_mode=full` merges self-contained;
`save_mode=adapter` folds the LoRA keys onto the freshly loaded base weights.
The LoRA scaling comes from the `lora_config` recorded in the checkpoint;
`--lora-alpha` overrides it (needed only for checkpoints predating the record).
AR models: `--library transformers`, no `--subfolder`. For adapter artifacts,
use `python -m unirl.tools.export_adapter --checkpoint ... --base ... --output ...`.
NFT runs can export the EMA shadow adapter with `--adapter old`.

For PE, point the exporter at one side's directory, for example
`checkpoint-1000/diffusion` or `checkpoint-1000/ar`, rather than at the common
parent directory. The exporters auto-detect both the legacy torch-format
`checkpoint.pt` and complete DCP checkpoints (`.metadata` plus `metadata.pt`);
an incomplete asynchronous DCP directory is rejected rather than partially
exported.

## Multiple optimizer updates per rollout

`TrainStack` and `UnifiedModelTrainStack` implement
`stack.num_updates_per_batch`. A value of `N` partitions each worker's rollout
shard into `N` **disjoint** mini-batches and runs one optimizer step per
mini-batch; it is not `N` epochs over the full rollout batch. The pre-update
policy anchor is prepared once and remains frozen across all `N` steps, so
later updates can use the algorithm's ratio/clip trust region against the same
rollout policy.

The stack rejects `N > 1` unless every participating algorithm declares
`supports_multi_update`. The per-worker batch must also divide evenly into `N`
updates. The unified stack slices corresponding AR and image mini-updates and
applies each pair in one shared optimizer step. Multi-update results retain
per-update metrics for logging as well as a rollout-level aggregate.

## Evaluation cadence

`eval_interval=0` disables evaluation. Trainers with evaluation support run a
baseline before training, then evaluate after every `eval_interval` completed
rollouts. Image, PE, unified, and ReFL trainers label a resumed baseline with
the restored step; AR, Async AR and SFT currently log that baseline at step 0. When
an evaluation and checkpoint fall on the same step, evaluation runs first.

- `ARTrainer` evaluates the requested prompt set in bounded batches and reports
  mean reward, also exposed as avg@k accuracy for binary evaluators.
  `AsyncARTrainer` quiesces its resident engine first.
- `DiffusionTrainer`, `PETrainer`, and `UnifiedModelTrainer` report image
  reward; optional `eval_rewards` suites can
  score the same generated samples or their own prompt sets. PE scores only the
  diffusion/image frontier. `AsyncDiffusionTrainer` reaches an empty hard
  boundary, syncs the current train version when needed, and then scores
  the resident rollout engine without offloading it afterwards.
- `AgenticTrainer` does not implement evaluation.

### Decoupling diffusion eval from the RL rollout

`DiffusionTrainer` (sync and async) evaluates with the training `sampling:`
block plus, in override order: `eval_eta` (default `0.0` — deterministic ODE;
`<= 0` also clears the SDE gate, `> 0` keeps the training gate and rejects a
step-count override), `eval_samples_per_prompt`, then the optional
`eval_sampling:` overlay, which accepts any plain `DiffusionSamplingParams`
field (object-valued fields such as `scheduler` / `sde_strategy` are rejected)
and inherits `sampling:` for every field it does not mention:

```yaml
sampling:                 # the RL rollout: cheap, stochastic
  num_inference_steps: 10
  guidance_scale: 1.0
  height: 512
  width: 512
  eta: 0.7
  samples_per_prompt: 8

eval_interval: 20
eval_samples_per_prompt: 1
eval_sampling:            # eval only; unset fields inherit `sampling`
  num_inference_steps: 28
  height: 1024
  width: 1024
logging:
  log_media: true         # also uploads the eval panel (below)
```

`eval_samples_per_prompt` is a real override whenever it differs from the
rollout's `samples_per_prompt`; the retired alias previously caused the
rollout fan-out to win silently. Diffusion sampling now has one field per
value: `samples_per_prompt` controls fan-out and `guidance_scale` controls
text CFG, including for BAGEL. The retired `num_samples_per_prompt` and
`cfg_text_scale` fields are not accepted.

CFG has no eval knob of its own: leave `guidance_scale` unmentioned and eval
runs at the training guidance (a CFG-off run cannot silently evaluate with CFG
on); name it in `eval_sampling:` to decouple the two. Unknown overlay fields
raise, and the retired per-field knobs
(`eval_cfg_text_scale`, `eval_num_inference_steps`, ...) fail fast with a
migration hint. Dynamic-shift models re-derive μ from the eval
steps/resolution, so a decoupled eval stays on the model's official schedule;
there is no per-eval time-shift override.

With `logging.log_media: true`, each eval also uploads up to `media_max_items`
generations to `eval/generated_media` (`eval/<suite>/generated_media` for
own-set suites) on the `eval/step` axis, captioned with prompt and reward. The
eval set is served in a fixed order and eval x_T is keyed on prompt content, so
at the default `eval_eta: 0` every eval renders the same prompts from the same
noise — a like-for-like filmstrip in which only the policy differs. An SDE eval
(`eval_eta > 0`) draws per-step noise seeded from the eval step, so its panels
vary by noise too; the trainer warns at startup then, as it does for pipelines
without driver-authored x_T. `media_log_interval` does not apply
(`eval_interval` already paces the panel).

## Gotchas

- **HI3 two-engine rollout returns whole chunks.** `rollout_pipeline_chunks > 1`
  overlaps the next chunk's AR with the current chunk's DiT using one pending
  call per engine, and `ar_num_replicas` (default: one per 8-GPU node) controls
  how many 4-GPU engine slots on multi-node pools run AR versus DiT. It
  preserves complete prompt trees and output order; smaller chunks can reduce
  per-engine AR batch throughput when `b_ar` per chunk drops below `max_num_seqs`.
- **Multi-update means disjoint optimizer mini-batches, not repeated full-batch
  epochs.** See [Multiple optimizer updates per rollout](#multiple-optimizer-updates-per-rollout)
  for the algorithm and divisibility constraints.
- **Agentic evaluation remains deferred.** `AgenticTrainer` has no evaluation
  phase; its recipe configures training only.
- **`layout` must be `"colocate"` or `"separate"`.** The trainside direct-sampling
  engine cannot live on a `separate` slab — `DiffusionTrainer.__init__` raises before
  spawning actors (it needs the pipeline as a local sibling).
- **`weight_sync` is built only when a `sync:` block is present** (dedicated engines);
  trainside sampling reads the live training weights and needs none (`self.weight_sync` stays `None`).
- **FSDP offload during `generate` is off by default** and force-gated off for trainside
  (it reuses the train model) and for DiffusionNFT (its EMA swap touches the backend around `generate`).
- **The bundle must be shared, not rebuilt** — the trainer injects one bundle into both
  pipeline and backend; a second `from_config` would silently desync replay. See [`../models/README.md`](../models/README.md).
- **FlashGRPO assigns one SDE step per prompt, by stratification.** `requires_per_sample_sde_index`
  makes the trainer put prompt `i` in stratum `i % pool_size`, issue one `generate` per step group
  *inside a single residency window*, then stamp `segment.sde_index_per_sample` and concatenate the
  groups into one track. Flash-GRPO wants exactly this granularity: the paper assigns one timestep per
  prompt with all of that prompt's rollouts sharing it, and asks for stratified assignment so the
  whole candidate pool is covered each rollout. Per-trajectory timesteps are not required.
- **The FlashGRPO batch must satisfy `batch_size % (pool_size * rollout dp_size) == 0`.** Each step
  group is one DP-scattered `generate`, and the handle rejects a call whose root-prompt count is not
  a multiple of `dp_size`; equal counts per step (stratification) then forces the product to divide
  the batch. At `batch_size=48` with `dp_size=8` the candidate pool can hold at most 6 steps, so the
  scheduler's `timestep_fraction` must be narrowed to match. The trainer checks this at startup, once
  the rollout is built, rather than letting a group of 1-5 prompts reach the handle.
- **The FlashGRPO groups merge before advantages.** The concatenation must happen before
  `compute_advantages`, because advantage normalization is batch-wide over the merged track. Each
  prompt's own rollouts already share one step, so the merged track still compares like with like.
- **FlashGRPO needs one root group per root row.** The per-prompt step draw indexes
  `Sample.split()`, the same list `Sample.select` gathers from. `split()` groups by root id,
  so duplicate root ids or an empty root part yield fewer groups than rows and would silently
  collapse the whole batch onto one request and one sigma. The trainer compares the two counts
  and raises instead.
- **A merged FlashGRPO track's shared fields are not per-sample truth.** `_stamp_sde_index_per_sample`
  requires the rollout's existing `[before, after, final]` latent slots, normalizes only
  `segment.indices` / `segment.sde_indices`, and clears `frontier.sampling_params.sde_indices` so
  `Sample.concat` / `Part.concat` can merge the groups. `sde_index_per_sample` (a `CONCAT` field) is
  the authoritative per-sample step; `PerSampleStepReplayMixin.replay_per_sample` indexes fixed
  latent slots `[:, 0]` / `[:, 1]`, not `latents_at()`. The driver preserves latent
  `TensorRef` handles without fetching or stacking their payloads; only the three
  shared trajectory indices are hydrated for layout validation.
- **The SDE candidate pool must not reach the final denoising step.** Step `T-1` stores two trajectory
  latents where earlier steps store three, and `torch.cat` cannot merge different `K`. The trainer
  raises at build time rather than failing mid-rollout. Keep the scheduler's `timestep_fraction` end
  below `(num_inference_steps - 1) / num_inference_steps`.
- **`rectification_indices` must equal the scheduler's candidate pool.** The per-sample rectification
  weight normalizes each sample's coefficient by the mean over `rectification_indices` while the step
  itself is drawn from `sde_candidate_pool()`; the two live in different config blocks, and a mismatch
  silently rescales the loss. The trainer fails fast instead.

## DAPO dynamic sampling (synchronous AR)

Run `python -m unirl.train_ar --config-name=ar/qwen3_grpo_dynamic_sampling_sglang`
for the opt-in recipe, or set `+dynamic_sampling_max_batches=8` on a synchronous
AR GRPO recipe. Zero (the default) retains the existing single-batch path. A
positive integer bounds the total generated batches per optimizer batch,
including the initial batch. `batch_size` remains both the generated prompt
batch size and the target number of retained prompt groups.

Each batch is scored before filtering. Whole groups with identical final rewards
are discarded; groups containing NaN or infinity are discarded and counted
separately. New data-source batches fill the deficit under the same rollout
weights. The first `batch_size` valid groups are trained; surplus valid groups
are discarded rather than carried across updates. Exhausting the budget raises
before training an undersized batch. This slice requires group-relative AR GRPO,
at least two siblings, and one input Part; async, agentic and diffusion trainers
are outside its scope. The filter uses the final reward after truncation policy.

`dynamic_sampling/generated_batches`, `generated_groups`, `valid_group_fraction`,
`nonfinite_groups`, `discarded_surplus_groups`, `unfiltered_reward_mean`, and
`retained_tokens` expose the sampling cost and selection. The unfiltered mean
covers finite rewards across **all** generated groups; normal reward metrics
cover only retained groups. Compare held-out evaluation against GPU time, not
filtered training reward against the unfiltered baseline. No convergence or
throughput benefit is assumed, especially for continuous reward models.

### Gotchas

- Extra batches consume the data source. `trainer_state.json` stores the consumed
  batch count and batch size when enabled. Resume fast-forwards the same seeded
  stream; dynamic sampling must remain enabled with the same batch size. It does
  not promise identical stochastic model generations after restarting.
- Refill request IDs are namespaced by the consumed batch count, so revisiting a
  dataset row cannot merge separate sampled groups. Advantages are computed only
  after selecting the final complete training batch.
- Each refill uses the existing generate/score residency boundary and preserves
  rollout weights across intermediate sleeps. This incurs extra transitions;
  generation efficiency must be measured on the target engine.
- LoRA refills re-push the staged adapter after waking the engine; they do not
  extract newer training weights. SGLang releases loaded adapters on sleep.
- Selected remote tensor slices can retain a whole generated batch's backing
  storage until training finishes. The batch budget therefore bounds memory
  retention as well as sampling attempts; size it for the target deployment.
- With SGLang memory saver enabled, dynamic sampling requires
  `enable_weights_cpu_backup=true`; otherwise sleep discards the weights needed
  by the next refill. This is checked before allocating trainer workers.
