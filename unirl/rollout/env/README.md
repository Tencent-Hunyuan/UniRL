# Agentic environments and tools

> **Where it fits:** environment/tool boundary inside the agentic *rollout* step —
> **rollout** → reward → advantage → train → sync. In: a frontier-filled `Sample`.
> Out: `Environment.step` returns `(observation, done, info)`; `ToolAgentHarness`
> discards `info`, stops on `done`, and appends a non-`None` observation as a `tool` `Part`.
> Full map: [`../../README.md`](../../README.md).

This package defines the environment/tool contracts used by agentic rollout. The turn loop
itself lives in [`unirl/rollout/harness/tool_agent.py`](../harness/tool_agent.py)
(`ToolAgentHarness` — worker-side task control flow); the distributed runtime hosting it is
[`AgenticRolloutEngine`](../engine/agentic/engine.py); trajectory storage is described by the
[`Sample`/`Part` types](../../types/README.md).

## Contracts

- `Environment.reset(request) -> Sample` performs per-trajectory setup and may augment or replace
  the request.
- `Environment.step(sample) -> (observation, done, info)` consumes the latest generated action.
  An observation is a decoded `Primitive`; `None` appends no turn. The environment, rather than
  the loop, decides when the episode is done.
- `Environment.close(sample)` is an optional, idempotent teardown hook. It must not raise.
- A `Tool` exposes a JSON function schema and `execute(arguments) -> str`. A `StatefulTool` instead
  implements the session lifecycle `session_start`, `execute_session`, and `session_end`.

`Environment` instances are shared by concurrent trajectory threads on a worker. Implementations
must therefore derive state from the `Sample`, keep it behind a per-trajectory key, or guard it
with locks.

## Synchronous execution

One turn is mechanically:

```text
Sample -> fork -> blocking generate -> environment.step
                                      | done
                                      +------> return Sample
                                      | observation
                                      +------> observe -> next turn
```

`ToolAgentHarness.run` calls `environment.reset` once, forks a one-sample continuation per
turn on the `"policy"` engine, and stops when the environment returns `done=True`, after
`max_turns`, or — at a turn boundary — when the runtime requests a cooperative suspension
(`HarnessContext.suspend_requested`).

`AgenticTrainer` expands `P` prompts into `P * n` tasks, and `RolloutManager`
dispatches each through a single engine slot. Ray actor concurrency lets each
worker run up to `per_worker_inflight` synchronous trajectories while the inner
backend batches requests.
`AgenticRolloutEngine.generate` runs one trajectory; manager `collect` provides
group completion, while `quiesce` provides turn-boundary suspension for cleanup.

## Trajectories and observations

A trajectory is one ordered `Sample.parts` chain:

```text
input(user) -> generated(assistant) -> observation(tool) -> generated(assistant) -> ...
```

`Sample.fork` appends a generated `Part` carrying sampling parameters and lineage-derived sample
IDs. The engine fills that frontier. `Sample.observe` appends a branch-one input `Part`, defaults
its role to `tool`, and carries no sampling parameters, so observations are conditioning rather
than trainable policy output. The next generation reconstructs its chat history from the ancestor
chain. Environments produce observations and termination; the trainer scores
valid terminal answers through its configured `RewardService`.

For SGLang, `AgenticTrainer` requests `no_stop_trim` so the next turn sees the assistant's
closing stop string (e.g. `</tool_call>`). Rendering the chat template again can still
change tokenization at turn boundaries.

### Manager quiescence

On manager `quiesce`, dispatch pauses and each in-flight turn finishes. A
nonterminal trajectory is checkpointed before its next turn, so generation is
never interrupted mid-turn. The manager returns retained queued or suspended
tasks according to its root filter. The public `AgenticTrainer` does not resume
these across optimizer steps: normal steps block until every requested group is
complete, and failure cleanup quiesces and discards unfinished work.

## Included environments and tools

`ToolEnvironment` reads the latest `Texts` frontier and parses the last Hermes/Qwen-style
`<tool_call>{...}</tool_call>`. It also accepts a balanced JSON object when a stop string removed
the closing tag. A valid call is dispatched and its raw text result becomes the next `tool`
observation; chat-template rendering adds any tool-response markup. Tool schemas are injected into
the inner engine's `chat_template_kwargs` when that configuration supports them, unless the recipe
already supplied `tools`.

The included tools are:

- `CalculatorTool`: whitelisted arithmetic AST evaluation.
- `SandboxTool`: a per-session persistent Python subprocess with timeout and output limits.
- `SearchTool`: batched Serper or SerpApi search; requires `SERPER_KEY_ID`. `SEARCH_PROVIDER=you` selects
  You.com instead: `YDC_API_KEY` uses the keyed API, and without it the keyless endpoint is used
  (about 100 searches a day, up to 50 results per query).
- `VisitTool`: Jina page reading with optional OpenAI-compatible summarization.

## Gotchas

- **Malformed or unknown tool calls do not crash the rollout.** A missing or malformed tool call
  is treated as a final answer; unknown tools, invalid arguments, and tool exceptions are returned
  to the model as error text rather than raised.
- **`ToolEnvironment.step` requires a `Texts` frontier.** Direct batched use keeps rows aligned
  with empty observations after one row finishes while a sibling continues; production execution
  uses one trajectory per task and avoids that mixed-row case.
- **Trajectory exceptions become `failed` outcomes; slot RPC errors poison the step.** The harness
  catches per-trajectory exceptions, logs them, and returns the partial trace as `failed` (excluded
  from GRPO statistics). A slot RPC failure poisons the manager and fails the training step;
  teardown failures are logged and suppressed.
- **Context overflow after turn 1 is scored; pre-turn-1 overflow is `failed`.** A trajectory
  becomes an `overflow` outcome when a subsequent prompt hits the SGLang server's input limit under
  `context_length`, or when a terminal turn (`done=True`) was cut at `max_new_tokens` (clamped to
  remaining context) without reaching EOS. It is scored like a completed trajectory. A prompt that
  overflows before the first turn has nothing to score and becomes `failed`.
- **`max_turns` must match between engine and environment.** `max_turns` is the hard engine bound;
  `Environment` declares `max_turns`, and `AgenticRolloutEngine.__init__` reads `env.max_turns`
  directly and requires it to equal `config.max_turns`. `ToolEnvironment` also terminates when no
  row calls a tool.
- **`Environment.close` always runs in `finally`.** `ToolAgentHarness.run` invokes `close` on
  success, failure, and suspension; teardown errors are logged, never raised.

The runnable agentic configuration is
[`examples/deep_research/deep_research_search_judge.yaml`](../../../examples/deep_research/deep_research_search_judge.yaml).
