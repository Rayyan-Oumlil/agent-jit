# agent-jit milestone 3 (AppWorld adapter, baselines, evaluation harness) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (inline) to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Everything needed to run the credibility evaluation (`docs/PLAN.md` section 6) except the paid run itself: a tool-loop agent, an AppWorld tool adapter, a budget-capped Anthropic client, three cache baselines, an episode harness with net-cost metrics, and a CLI that runs end to end on a mock LLM.

**Architecture:** Library code stays free of third-party imports: adapters take injected clients (`world.execute`, `client.messages.create`). Baselines and metrics live in `src/agent_jit/eval/`. The CLI lives in `benchmarks/` and is the only place that imports `appworld` or `anthropic`.

**Tech Stack:** Python 3.11, pytest + hypothesis, ruff, mypy --strict (src and tests only). AppWorld 0.1.3.post1 in a separate venv (`Desktop/appworld-env`), used only by the CLI.

**Spec:** `docs/superpowers/specs/2026-11-28-agent-jit-design.md`, `docs/PLAN.md` section 6, `docs/week1-appworld-checks.md`.

## Global Constraints

- No API spend during this milestone's build: tests use mocks. The paid run needs the owner's "go" on a dollar estimate; model is `claude-haiku-5-5` only; the client enforces a token budget.
- The API key is never written to a file, a commit, a log or a test. It is read from `ANTHROPIC_API_KEY` only.
- Unannotated tools are `write`. A tool is `read` only if its AppWorld name starts with `show_` or `search_`, or is `login`.
- Net cost includes compile cost: metrics add compiler tokens to the episode that triggered them.
- Cache baselines never skip the success check: a cache hit that does not perform a task's writes fails the state check.
- Every number in docs comes from a committed script; baselines are labeled with what they are (the semantic cache is a lexical stand-in, not embeddings).
- ruff, mypy --strict and pytest stay green; each task commits.

## Review Focus

- A login `access_token` flows between steps: tool results must stay plain dicts so provenance can bind them.
- A tool that fails with an HTTP error must surface as `ToolRejected` (nothing happened), never as a result dict that looks successful.
- Budget exhaustion must stop before the next call, not after, and must be reported, not swallowed.
- A cache hit must still be scored by the state check, never counted as success by default.
- Cumulative curves must count compile tokens exactly once.

---

### Task 1: Generic tool-loop agent

**Files:** Create `src/agent_jit/adapters/__init__.py`, `src/agent_jit/adapters/loop_agent.py`; Test `tests/unit/test_loop_agent.py`

**Interfaces:**
- Produces: `async def tool_loop_agent(request: str, llm: LLMClient, tools: ToolCaller, history: Sequence[Message], max_turns: int = 12) -> str` (matches the `Agent` alias).

- [ ] Test `test_loop_agent_completes_refund_with_scripted_llm`: with `ScriptedLLM` and `ToyEnv`, request "Refund order 8821" returns "Refunded 125 for order 8821." and `env.refunds["8821"] == 1`.
- [ ] Test `test_loop_agent_feeds_rejections_back_as_error_results`: a tool raising `ToolRejected("nope")` yields a tool message whose JSON is `{"error": "nope"}` and the loop continues.
- [ ] Test `test_loop_agent_raises_when_turn_cap_is_hit`: an LLM that always calls a tool raises `RuntimeError` after `max_turns` replies.
- [ ] Implement by generalizing `tests/toy_agent.refund_agent`; tool results are `json.dumps(result, default=str)`.
- [ ] Run `pytest tests/unit/test_loop_agent.py -q` (Expected: 3 passed); commit `feat: add generic tool-loop agent`.

### Task 2: AppWorld tool adapter

**Files:** Create `src/agent_jit/adapters/appworld.py`; Test `tests/unit/test_appworld_adapter.py`

**Interfaces:**
- Produces: `class WorldLike(Protocol): def execute(self, code: str) -> str`; `def classify_effect(tool_name: str) -> Effect`; `def specs_from_docs(docs: Sequence[Mapping[str, Any]]) -> tuple[ToolSpec, ...]` (name is the doc's `function.name`, schema is `function.parameters` plus a `"description"` key, effect from `classify_effect`); `class AppWorldTools` implementing `ToolCaller`, constructed as `AppWorldTools(world: WorldLike, docs: Sequence[Mapping[str, Any]])`.

- [ ] Test `test_classify_effect`: `spotify__show_account` and `venmo__search_users` and `spotify__login` are `read`; `spotify__like_song`, `venmo__create_transaction`, `supervisor__complete_task`, and an unknown name are `write`.
- [ ] Test `test_specs_from_docs_keep_description_and_drop_canary`: description appears under `schema["description"]`; the canary key is absent.
- [ ] Test `test_call_runs_code_and_parses_dict_output`: a fake world records the code `print(apis.spotify.show_account(**{'access_token': 't'}))`; output `{'a': 1}` (Python repr) is returned as `{"a": 1}`; JSON output also parses; a list parses.
- [ ] Test `test_failed_execution_raises_tool_rejected`: output starting with `Execution failed` raises `ToolRejected` carrying the last line of the message.
- [ ] Test `test_unknown_tool_raises_key_error` and `test_unparseable_output_is_returned_as_text`.
- [ ] Implement: parse with `json.loads`, then `ast.literal_eval`, else the raw string; reject names not in the docs before executing anything.
- [ ] Run tests (Expected: pass); commit `feat: add AppWorld tool adapter`.

### Task 3: Budget-capped Anthropic client

**Files:** Create `src/agent_jit/adapters/anthropic.py`; Test `tests/unit/test_anthropic_adapter.py`

**Interfaces:**
- Produces: `ALLOWED_MODELS = frozenset({"claude-haiku-5-5"})`; `class BudgetExceeded(Exception)`; `class AnthropicLLM(client: Any, model: str, budget_tokens: int, max_output_tokens: int = 1024)` with `async def complete(messages, tools) -> Reply` and read-only `tokens_used: int`, `calls: int`. `client` has `messages.create` (async), as in the `anthropic` SDK's `AsyncAnthropic`.

- [ ] Test `test_model_must_be_allowed`: another model name raises `ValueError`.
- [ ] Test `test_converts_messages_and_tools`: user/assistant/tool messages map to Anthropic blocks (`tool_use`, `tool_result` with `tool_use_id`), tools map to `{name, description, input_schema}`; the last tool carries `cache_control` so the tool list is cached.
- [ ] Test `test_reply_carries_tool_calls_and_tokens`: a `tool_use` block becomes a `ToolCallReq`; tokens are input + cache creation + cache read + output.
- [ ] Test `test_budget_checked_before_each_call`: after usage reaches the budget the next `complete` raises `BudgetExceeded` and `client.messages.create` is not called again.
- [ ] Implement; the client is injected so no `anthropic` import is needed.
- [ ] Run tests; commit `feat: add budget-capped Anthropic client`.

### Task 4: Episode records and baselines

**Files:** Create `src/agent_jit/eval/__init__.py`, `eval/metrics.py`, `eval/baselines.py`; Test `tests/unit/test_eval_baselines.py`, `tests/unit/test_eval_metrics.py`

**Interfaces:**
- Produces: `@dataclass(frozen=True) EpisodeResult(request: str, answer: str, tokens: int, compile_tokens: int, seconds: float, path: str, success: bool)`; `cumulative_net_tokens(results: Sequence[EpisodeResult]) -> list[int]` (running sum of `tokens + compile_tokens`); `summarize(results) -> dict[str, float]` with `success_rate`, `hit_rate` (path in {"cache","compiled"}), `fallback_rate` (path "fallback"), `p50_seconds`, `p95_seconds`, `net_tokens`.
- Baselines share `class Baseline(Protocol): async def run(self, request: str, tools: ToolCaller) -> tuple[str, int, str]` returning `(answer, tokens, path)`; classes `PlainBaseline(agent, llm)`, `ExactMatchCache(inner)`, `SemanticCache(inner, threshold=0.8)` (Jaccard similarity over lowercase word sets, labeled lexical), `LoopReplay(inner, threshold=0.8)`.

- [ ] Metrics tests: `cumulative_net_tokens` adds compile tokens once; `summarize` on a hand-built list gives exact rates and nearest-rank percentiles; empty list returns zeros without dividing by zero.
- [ ] Baseline tests: plain counts LLM tokens; exact cache hits only on identical text and returns 0 tokens on a hit; semantic cache hits on a near-duplicate and misses below the threshold; both caches store only answers of runs that finished, and a hit executes no tools (a counting `ToolCaller` sees 0 calls); `LoopReplay` replays the first run's tool calls verbatim (same names and args, in order) for a similar request and returns the recorded answer, so it performs the old arguments (test shows the stale order id).
- [ ] Implement; commit `feat: add evaluation metrics and cache baselines`.

### Task 5: Episode harness

**Files:** Create `src/agent_jit/eval/harness.py`; Test `tests/unit/test_eval_harness.py`

**Interfaces:**
- Produces: `@dataclass Episode(request: str, tools: ToolCaller, check: Callable[[], bool])`; `async def run_episodes(episodes: Iterable[Episode], run: Callable[[str, ToolCaller], Awaitable[tuple[str, int, str]]], compile_tokens: Callable[[], int] = lambda: 0) -> list[EpisodeResult]`. `compile_tokens` is read after each episode and the delta since the previous episode is attributed to it.

- [ ] Test `test_check_decides_success_not_the_runner`: a runner returning an answer but a failing `check` gives `success=False`.
- [ ] Test `test_compile_token_deltas_attach_to_the_triggering_episode`.
- [ ] Test `test_runner_exception_is_recorded_as_failure_and_run_continues` (path `"error"`).
- [ ] Test end to end with the toy env: plain vs wrapped `AgentJIT` over 5 refund episodes; the cumulative curve for the wrapped one stops growing once compiled.
- [ ] Implement; commit `feat: add episode harness`.

### Task 6: AppWorld CLI (mock first)

**Files:** Create `benchmarks/appworld_eval.py`; Test: manual run recorded in `docs/week1-appworld-checks.md`

- [ ] CLI flags: `--llm mock|haiku`, `--tasks N`, `--budget-tokens N` (required for haiku), `--out`. Loads docs like `appworld_check1.py`; one fresh `AppWorld` per episode, `check = world.evaluate().success`.
- [ ] Mock LLM: calls `supervisor__show_profile` then `supervisor__complete_task(answer="mock")`; proves the plumbing (tools run, evaluator runs); success is expected False.
- [ ] Haiku mode reads `ANTHROPIC_API_KEY`, builds `AnthropicLLM(AsyncAnthropic(), "claude-haiku-5-5", budget)`, refuses to start without `--budget-tokens`.
- [ ] Run the mock on 3 tasks inside the AppWorld venv (Expected: 3 episodes recorded, no exception); ruff clean; commit `feat: add AppWorld evaluation CLI`.

### Task 7: Wrap-up

- [ ] Whole suite: `pytest -q`, `ruff check .`, `mypy --strict src tests` all green.
- [ ] README status line for milestone 3 (what exists, what has not been run).
- [ ] Final review of the branch by a fresh reviewer; fix Critical/Important findings with RED-GREEN tests.
- [ ] Report the dollar estimate for the 5-task Haiku smoke test and wait for "go" on that number.
