# Reward

> **Where it fits:** the *reward* step of the loop —
> rollout → **reward** → advantage → train → sync. In: the rollout engine's
> response `Sample`. Out: per-sample rewards (which the trainer turns into advantages).
> Full map: [`../README.md`](../README.md).

<div align="center">
  <img src="../../assets/reward-flow-new.png" alt="UniRL reward: score_and_attach turns the rollout output (decoded image or text) into a per-sample reward via exactly one backend — local is a single in-process scorer (PickScore, CLIP, HPS, OCR, GenEval2, …) while remote is an HTTP server that runs a panel of reward models (required_rewards) and weight-aggregates them (weighted_sum, mean, min, max) into one reward plus the per-model breakdown; the trainer then z-scores that reward into the advantage" width="100%">
</div>

*One `RewardService` wraps **one backend**: a single in-process scorer (local) or a remote HTTP server that runs and weight-aggregates a **panel** of reward models. The per-sample reward it attaches is what the trainer z-scores into the advantage.*

## What it is

`unirl.reward` scores what a rollout produced — an image, a video, or text — and
writes a per-sample reward back onto the Sample's frontier Part. A `RewardService` wraps
exactly **one** `RewardBackend`: either a local in-process scorer (PickScore, HPS,
CLIP, OCR, GenEval2, math, multiple-choice, video, …) or `RemoteRewardBackend`, a
thin HTTP client for the standalone server in `unirl-reward-service/`.

Turning rewards into advantages is the trainer's job
(`Part.compute_advantages`); generating the media is the rollout engine's.

## Local scorer registry

The canonical built-in names are the keys in
[`local/registry.py`](local/registry.py). `VideoRewardScorer` resolves its
`inner_model_name` through the registry; recipes otherwise instantiate the
listed scorer classes directly with Hydra `_target_`.

| Registry key | Input | Purpose and restrictions |
|---|---|---|
| `aesthetic` | image | Registered placeholder; model loading and scoring are not implemented. |
| `clip` | image | CLIP prompt-image similarity. |
| `geneval2` | image + evaluation questions | Local Qwen3-VL Soft-TIFA scorer; `vqa_list` comes from row metadata or a configured dataset file; rows with neither score 0. |
| `hpsv2` | image | HPS v2 prompt-image preference. |
| `hpsv3` | image | HPS v3 prompt-image preference. |
| `hpsv3pp` | image | HPSv3++ scorer; requires its source checkout/config and accepts a local or Hugging Face-hosted checkpoint. |
| `image_reward` | image | ImageReward prompt-image preference. |
| `ocr` | image | OCR similarity against the quoted target span in the prompt. |
| `pickscore` | image | PickScore prompt-image preference. |
| `videopickscore` | video | PickScore on one configured representative frame. |
| `videoclipdelta` | video + condition video | Prompt alignment minus similarity to the source video; V2V only. |
| `videoalign` | video | Vendored VideoAlign prompt-video scorer. |
| `mc_exact_match` | text + metadata | Multiple-choice answer match against `metadata.answer`; rows without it score 0 rather than raising. |
| `clap` | generated audio/video | CLAP prompt-audio alignment for T2AV output; requires the generated audio and its sample rate. |
| `imagebind` | generated audio/video | ImageBind audio/video/text alignment; noncommercial upstream license. `RewardService` rejects it for training unless `mode` is `text_video` or `all` with a positive `text_video` weight (override with `require_prompt_video: false`). |
| `composite` | image, video, or text (one kind) | Aggregates a panel of inner backends, local or remote, with optional score-only `monitors`; a video panel reports prompt-video coverage only through a contributing training scorer (see Gotchas). |
| `per_domain` | image + metadata | Routes rows by `metadata.domain` to configured inner scorers. |

`MathVerifyRewardScorer` (`math_verify`) and `LLMJudgeRewardScorer`
(`llm_judge`) are valid direct recipe targets but are not entries in the
built-in registry. `VideoRewardScorer` is a wrapper whose
`inner_model_name` must resolve through the registry; it is not a registry key
itself. The standalone HTTP service has a separate registry and deployment
matrix in [`../../unirl-reward-service/README.md`](../../unirl-reward-service/README.md).

## Why it exists

RL is only as good as its reward signal, and two things about that signal are
easy to get wrong — so this module owns both:

- **One interface over many scorers.** Local or remote, image/video/text, the
  trainer always calls the same `score_and_attach(reward, sample)` and never touches a
  backend. Swapping PickScore for a remote multi-reward server is a recipe change,
  not a code change.
- **A bad reward must stop the step, not poison it.** A single NaN, null, or
  failed inference call would silently skew a whole GRPO group's advantages. The
  service fails loud: any non-finite or missing reward raises instead of flowing
  into training.

## How it works

Everything goes through one function, `score_and_attach(reward, sample)`
(`service.py`). It runs where the Sample lives — the driver for a reward Handle, the
worker for `RewardStack`'s local sibling — and sends only the scoring payload through
the `RewardService.score(request)` RPC, so segments, encoded conditions, and other
training fields never cross to the reward workers. It never mutates the input Sample —
it returns a fresh one sharing every non-reward field. Per call it:

1. **Refuses precomputed rewards** — raises if the frontier Part already has
   `rewards` (actor-side scoring is the only writer).
2. **Builds the request** — pairs the frontier's generated media with its aligned
   prompts and non-text conditioning in a row-aligned `RewardRequest`.
3. **Scores per DP shard** — `RewardRequest` is a `Batch`, so `score` DP-shards
   frontier rows and hands each shard to `backend.compute_rewards`, getting back
   rewards, per-component rewards, and per-sample success flags.
4. **Fails fast** — raises and names the sample if any failed.
5. **Applies the AR truncation policy** — only when the scored Part is a
   variable-length AR generation (fixed-length AR media such as Janus-Pro image
   tokens always reaches `max_new_tokens` and keeps its reward).
   `truncated_reward: zero` (default) assigns reward 0 to a trace that hit
   `max_new_tokens`, `keep` preserves the scorer result, and `soft` adds a
   penalty that grows linearly over the last `overlong_buffer_len` tokens,
   scaled by `overlong_penalty_factor`.
6. **Attaches** the merged `rewards` + `component_rewards` and returns the Sample.

Pointwise backends score rows independently, so splitting a GRPO group across reward
shards is safe; group backends such as `PairwiseRewardBackend` set
`requires_complete_groups = True` and require contiguous prompt groups aligned with
reward DP shards.

A backend is just `compute_rewards(request) -> RewardResponse`. Local scorers
(`local/`) subclass `LocalRewardBackend` and implement `_compute_model_rewards`;
the remote backend (`remote.py`) sends one or more bounded `POST /score` calls,
multiplexes every requested reward in each item, and derives success from the
merged response.

### Micro-batching the rollout so a remote reward overlaps generation

`RewardStack` (`stack.py`) is an optional role for the diffusion training path, built
beside the rollout engine on the same Worker. Given one DP shard it slices the frontier
Part into micros of `micro_batch_size` rows, generates
and scores each micro in-process through its rollout and reward siblings, and
concatenates the scored Parts back into one Sample. The driver then skips
`_reward_phase()`.

```yaml
reward_stack:
  _target_: unirl.reward.stack.RewardStack
  micro_batch_size: 8      # rows per micro; whole-group engines/rewards can extend the boundary
  overlap: false           # true: score each micro on a thread while the next ones generate
```

A micro can be as small as one row. An engine that packs a whole
`samples_per_prompt` group into one request (the vLLM-Omni SD3 and Qwen-Image t2i
adapters) reports this through `packs_groups`; there a micro is
extended to the end of the group it would otherwise split, so the group is the floor.
vLLM-Omni BAGEL packs whatever contiguous siblings a micro holds, so it, SGLang and the
trainside engine take micros of any size unless the reward backend sets
`requires_complete_groups`, as `PairwiseRewardBackend` does.

It pays for a reward that costs real time relative to generation, which in practice
means one served from other GPUs: colocated with PickScore the stack recovers 0.15 s of a
108.8 s step. Measured with one 8-GPU training node (BAGEL it2i at one request per
sample, 256 rows per rollout, 4 micros per rank) and EditScore behind `reward_service.direct_server` on another node,
the serial micro loop takes generate+reward from 127.5 s to 111.6 s with an 8B judge and
from 180.1 s to 144.7 s with a 72B one. Two things change: each rank's micros reach the
scorer as they finish instead of every rank arriving together after the whole shard, and
the driver's scoring dispatch round trip disappears; making the POSTs smaller on its own
(`RemoteRewardSpec.request_batch_size`) is slower than the baseline on all three judges.

`overlap: true` runs the scoring calls on one thread in micro order and generation never
waits for a score. It adds to the serial loop only while the scorer has headroom (8B:
111.6 s to 106.8 s); a saturated scorer (72B) bounds the step by its throughput however
the calls are scheduled. A scorer that fails raises after the next micro generates.

The BAGEL it2i times above predate #547: the vLLM-Omni rollout then ran upstream's own
img2img prefill (a 4902-token ViT prefix at 512x512) instead of the trainside contexts
(1227 tokens), and it2i generation has taken about a quarter less time since. They have
not been re-measured.

Once the shard has left the worker the driver has the stack collect garbage (the memory
monitor's `gc.collect` + `empty_cache` loop): the micro loop leaves enough Python garbage
behind that the next train phase otherwise ran 5-8% slower, 191.8 s against 177.5 s with
the remote judge and 59.5 s against 54.3 s with local PickScore, both now below the
no-stack path; `gc.collect` alone recovers it, `empty_cache` alone does not. The driver logs each rollout's
per-rank split (`reward stack timing: ... generate_s=<max>/<mean> score_s=... wall_s=...`)
and adds `stack_generate` / `stack_score` to the perf phases; the driver-side `generate`
and `reward` timers do not fire under the stack.

### Pairwise feedback

The [SD3 DiffusionART pairwise recipe](../../examples/diffusion/sd3/sd3_diffusionart_pairwise.yaml)
compares two candidates per prompt (`K=2`). Set `PAIRWISE_JUDGE_ENDPOINT` to the full
OpenAI-compatible chat completions URL and `PAIRWISE_JUDGE_MODEL` to a multimodal model
that accepts two images. For a protected endpoint, set `PAIRWISE_JUDGE_API_KEY` in the
reward workers' environment. Run from the repo root:

```bash
bash examples/run_experiment_single_node.sh diffusion/sd3/sd3_diffusionart_pairwise
```

[`PairwiseImageJudge`](pairwise.py) sends each prompt and both generated images in one
request. It accepts `A`, `B`, or `TIE`. Failed or malformed replies abort scoring.
This judge supports text-to-image generation without conditioning media.

For a pointwise model such as PickScore, set `reward.backend.judge` to the following
mapping in place of the HTTP judge. `ScalarComparisonJudge` scores each candidate
independently and compares the two finite scores. Equal scores yield a tie.
For variable-length AR text, set `reward.truncated_reward: keep`. Scoring rejects
per-candidate truncation penalties because they can change a winner or break a tie.

```yaml
judge:
  _target_: unirl.reward.pairwise.ScalarComparisonJudge
  backend:
    _target_: unirl.reward.local.pickscore.PickScoreRewardScorer
    base_device: cuda
    config:
      _target_: unirl.reward.local.pickscore.PickScoreSpec
```

Each candidate enters exactly one comparison within its parent prompt. A winner
receives 1, a loser 0, and both candidates in a tie receive 0.5. DiffusionART
uses these labels in its usual covariance. The mean label is always 0.5 over a
complete group. The scorer marks the rewards as pairwise so ART can keep tied
rows at the old velocity whenever the rollout contains a decisive comparison.
To measure absolute quality, add a separate scalar scorer under
`eval_rewards` and set a positive `eval_interval` (for example, `eval_interval: 20`).
The default interval of zero disables periodic evaluation and its extra scorers.

### Managed image scorers

`ManagedScorerProcessBackend` is the environment-isolated, rank-affine middle
ground between local and externally deployed rewards. Each reward worker launches
one scorer child with an explicit Python executable; the child inherits that
worker's single visible GPU and serves only its local prompt-tree shard over
loopback HTTP. The initial capability is deliberately limited to image and
image-edit histories.

Its config separates process ownership, scorer construction, and remote-client
semantics:

```yaml
backend:
  _target_: unirl.reward.managed_process.ManagedScorerProcessBackend
  base_device: cpu
  config:
    _target_: unirl.reward.managed_process.ManagedScorerProcessSpec
    process:
      _target_: unirl.reward.managed_process.ManagedProcessConfig
      python_executable: /venvs/reward/bin/python
      service_root: /workspace/UniRL/unirl-reward-service
    scorer:
      _target_: unirl.reward.managed_process.ManagedScorerConfig
      name: editreward
      history_kind: image_edit
      params: {device: cuda, checkpoint_path: /models/EditReward}
    client:
      _target_: unirl.reward.remote.RemoteRewardSpec
      base_url: managed://rank-affine
      required_rewards: [editreward]
      input_kind: image
      request_batch_size: 8
    gpu_residency: resident
```

`request_batch_size` bounds transport/scorer calls independently from the DP
shard size. Identity echo is required for managed children. The parent manages
GPU residency through the child's `onload`, `offload`, and `shutdown` endpoints;
`drain` remains available for explicit synchronization.

**Extending it:** a new local scorer is usually a file in `local/` subclassing
`LocalRewardBackend` (set `canonical_model_name`, implement `_load_model` +
`_compute_model_rewards`, add a `<Name>Spec`), wired in a recipe by `_target_`. A
new remote reward needs no UniRL code — add it to the server and list its name in
`RemoteRewardSpec.required_rewards`.

## Gotchas

- **Pairwise scoring requires complete parent-prompt groups at the reward worker.**
  `RewardService.score` shards `RewardRequest` into contiguous equal chunks (keep
  `batch_size` divisible by `reward.dp_size` and siblings contiguous); `RewardStack`
  extends micro boundaries to retain all siblings, including interleaved groups. A direct
  partial request fails even if its candidate count is even. Keep train and eval
  `samples_per_prompt` equal to the even `group_size`. Candidate IDs must be
  unique and supplied group IDs must match their parents. The judge receives
  adjacent pairs; the backend restores labels to input row order. Pairing uses
  sorted candidate IDs and a private RNG seeded by the parent ID and `seed`,
  so the same IDs retain their partners across row order and DP placement.
- **`reward_stack:` is colocate-only and DP-only** — the trainer rejects `layout:
  separate`, `reward_fraction > 0`, `reward_resident: false`, `sp_size > 1` and
  `tp_size > 1`: the stack needs the engine and the reward as in-process siblings, it
  scores inside the rollout residency window (a local GPU scorer shares its peak with
  the awake engine, and the trainer stays parked through scoring under
  `train_resident: false`), and every rank of an SP or TP group would score the same
  shard or hand the stack nothing. The engine's own chunk loop goes inert, including
  `sglang_diffusion`'s per-chunk `empty_cache`; set `micro_batch_size` to
  `rollout.forward_batch_size` to keep the trainside engine's chunk boundaries and its
  per-step SDE noise draw order.
- **No scorer that draws from the global RNG may run under `overlap: true`** — SD3's
  per-step SDE noise comes from the shared global CUDA generator (`sde/kernels.py:300`,
  `generator=None`), so a scorer drawing on the scoring thread interleaves with the
  sampler's draws in an unspecified order and makes the rollout itself
  nondeterministic. PickScore, CLIP and HPS draw nothing; a sampling in-process LLM
  judge or a diffusion-based scorer does, so keep those on `overlap: false`. A
  colocated GPU scorer also shares the default CUDA stream with generation, so only its
  CPU-side work overlaps; the thread pays off for a remote scorer.
- **A non-finite/missing reward fails the whole step, by design** — fix the scorer.
  `raise_on_failure=False` (remote only) does *not* let training continue on it: the
  backend returns zeros with `successes=[False]`, and `RewardService.score`'s fail-fast
  then raises on those flags anyway. So it can't silently zero-poison a group; leave
  it `True`.
- **`monitor_rewards` scores a remote component without training on it.** A name is listed
  in `required_rewards` (trains) or in `monitor_rewards` (score-only), never both; a name in
  both is rejected at config time. The client sends `[*required_rewards, *monitor_rewards]`
  as the wire `required_rewards`, so the server still scores a monitor. The client leaves it
  out of the `aggregation_method` input and the `weighted_sum` weight total, and reports it
  in `component_rewards` as `monitor_<name>`, so `required_rewards` cannot also contain that
  name. A monitor cannot have a `reward_weights` entry, and a missing or non-finite monitor
  fails the sample like any training reward.
- **`CompositeRewardScorer` and `RemoteRewardBackend` share one panel rule, [`panel.py`](panel.py).**
  `aggregation_method` is `weighted_sum` (divides by the weight total; a total `<= 0` gives
  `0.0`), `linear_sum` (no division), `mean`, `min`, or `max`; the last three ignore weights.
  A non-finite aggregate (overflow) raises instead of returning a reward.
  The composite defaults to `weighted_sum`, so a recipe that sums raw weighted scores must
  set `linear_sum` or its reward is divided by the weight total. `aggregate_panel` computes in
  the dtype of the scores it is given: the remote backend passes Python floats and the
  composite passes float32 scalars in scorer order. The three T2AV recipes depend on that
  float32, in-order accumulation bit-for-bit; changing the dtype or the order changes their
  rewards in the last bits.
- **Composite `monitors` are scored on the same request and never aggregated.** They report
  as `monitor_<name>`, cannot carry `weights`, must consume the same input kind as `scorers`,
  and do not satisfy the prompt-video requirement. Any inner failure, wrong row count, or
  non-finite score, from a scorer or a monitor, fails the whole batch.
- **`input_kind` must match the media** (`image`/`video`/`text`) — it picks which
  decoded key the backend sees. Remote allows only `image`/`video`; local scorers
  may be `text`.
- **`math_verify` grades each batch in a `forkserver` child.** Its
  `signal.alarm` timeouts require the main thread, which threaded Ray actors do not
  provide. The forkserver preloads `math_verify` and the scorer module, avoiding
  repeated imports without inheriting the worker's threaded process state. The parent
  waits on both the result pipe and child sentinel; keep `proc.start()` inside the
  cleanup boundary so startup failures also release resources. Per-operation timeout
  is `UNIRL_MATHVERIFY_TIMEOUT_S` (default 10s), with a hard batch cap of
  `3 * timeout * jobs + 60s`. Wrong or unparsable answers return 0.0, while child,
  IPC, and batch-timeout failures raise. Teardown uses `SIGKILL` plus a bounded join;
  do not replace it with `multiprocessing.Pool.terminate()`, whose worker join is
  unbounded.
- **`base_device` is ignored by the remote backend** (it's HTTP-only); local
  scorers honor it, falling back to CPU with a warning if CUDA is unavailable.
- **`RewardBackend.load()` materializes models and managed child processes after graph validation** —
  `LocalRewardBackend.__init__` and `ManagedScorerProcessBackend.__init__` store and validate
  configuration without loading weights or spawning a child process; `RewardService.__init__`
  calls `load()` once after its own validation so an invalid reward graph fails before any
  checkpoint read, child-process boot, or GPU allocation. `load()` is idempotent and the base
  implementation is a no-op (`RemoteRewardBackend` inherits it since the external HTTP server
  owns its own lifecycle). Composite/wrapper backends (`CompositeRewardScorer`,
  `PerDomainRewardScorer`, `VideoRewardScorer`, or any custom wrapper) fan `load()` out to
  their children just like `offload`/`onload`/`dispose`, and any scorer constructed directly
  outside `RewardService` must call `load()` before `compute_rewards`.
- **Prompt-based rewards use the generation prompt by default.** Set
  `prompt_source: original` to score against the original user prompt instead.
- **A training `reward:` must relate the prompt to the video.** `RewardService`
  rejects a backend whose `covers_prompt_video()` is false — e.g. imagebind
  `mode: audio_video`, which scores generated audio against generated video and is
  maximised by collapsing both. `eval_rewards` suites are exempt, so such a score
  can still be measured there; set `require_prompt_video: false` to train on it anyway.
- **A video `CompositeRewardScorer` covers prompt-video only through a training scorer that
  contributes to the reward and itself covers it.** Under `weighted_sum` / `linear_sum` a scorer
  contributes when its weight is `> 0` (none do under `weighted_sum` with a weight total `<= 0`,
  where the reward is a constant `0.0`); under `mean` / `min` / `max` every training scorer
  contributes, because those methods ignore `weights`. A monitor never counts. A panel that
  holds a prompt-video-capable training scorer but no coverage is rejected at construction. A
  panel with no capable training scorer (for example `clap` alone) constructs and reports
  `covers_prompt_video() == False`, so `RewardService` rejects it for training and a parent
  composite does not treat it as coverage.
