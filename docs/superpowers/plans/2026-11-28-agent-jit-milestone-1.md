# agent-jit Milestone 1: End-to-End Toy Demo

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** On a toy agent with no API key: two recorded runs, one compiled run with zero inner LLM calls, and a guard failure that falls back without repeating a write.

**Architecture:** Tool calls pass through two wrappers, `RecordingTools(JournaledTools(ToolRegistry))`. Successful traces are bound (where each argument came from), guarded, and emitted as Python source; a router picks a skill and the runtime executes it, handing synthetic tool history to the agent on failure.

**Tech Stack:** Python 3.11+, standard library only at runtime (sqlite3, asyncio, dataclasses); pytest, pytest-asyncio, Hypothesis, ruff, mypy --strict; hatchling.

**Spec:** `docs/superpowers/specs/2026-11-28-agent-jit-design.md` (also read `docs/PLAN.md`, `START_HERE.md`, `CLAUDE.md`).

This is plan 1 of 3. Plan 2: alignment and branches, schema-hash invalidation, ROI gate, circuit breaker, stats, chaos tests. Plan 3: week-1 AppWorld checks, adapters, baselines, evaluation, docs.

## Global Constraints

- Python 3.11+; src layout; package `agent_jit`; CI on 3.11 and 3.12; Apache-2.0.
- `ruff check`, `mypy --strict src tests`, `pytest` all pass at every commit.
- Async public API. Unannotated tools are `write`. `irreversible` steps are never compiled.
- No API spend; every test and the demo use mock LLMs.
- No number in any doc unless a committed script produced it.
- IR types are frozen dataclasses; nothing mutates a recorded trace.
- Fail loudly: no silent fallback for non-JSON values, unknown tools or corrupt rows.
- Plain commit messages with no AI attribution. Push after each task.

## Review Focus

1. A write times out or is cancelled: marked `unknown`, never re-executed, no further writes in that run (Task 7).
2. The router returns an id that is not in the request: no route (Task 10).
3. Tool output containing quotes, newlines or Python code: stays inert data in generated source (Task 8).
4. A short value matching inside a longer one (`821` in `8821`): not treated as provenance (Task 4).
5. A read that only checks something, with no value flowing onward, before a write: never sliced away (Task 5).

## File Structure

| File (under `src/agent_jit/`) | Responsibility |
|---|---|
| `ir.py` | Frozen types and exceptions shared by all modules |
| `tools.py` | Tool registry and the `ToolCaller` / `LLMClient` protocols |
| `tracer.py` | Recording wrappers |
| `store.py` | Trace persistence |
| `provenance.py` | Argument binding |
| `slicer.py` | Dead-read removal |
| `guards.py` | Guard synthesis and checking |
| `journal.py` | Write-ahead journal and dedupe |
| `compiler.py` | Traces to Python source |
| `runtime.py` | Execution and synthetic history |
| `router.py` | Skill selection and parameter validation |
| `core.py` | `AgentJIT` facade |
| `demo.py` | Toy tools, mock LLM, five scripted runs |

---

### Task 1: Check the closest new prior work

**Files:** Create: `docs/prior-work-notes.md`

- [ ] **Step 1:** Read ReTrace (https://dev.to/mech_app_ai/retrace-distilling-agent-workflows-into-planner-free-code-2634) and the original work it summarizes, then arXiv 2611.00628 and arXiv 2611.10022.
- [ ] **Step 2:** For each, record: link, date read, what it does, whether it has guards, mid-run fallback, handling of writes, net cost including routing, and public code. Mark anything not read in full.
- [ ] **Step 3:** Commit `docs: add prior-work notes`.
- [ ] **Step 4: Stop and report** if any of them already has guards, mid-run fallback and write safety together.

### Task 2: Scaffold, IR and tool registry

**Files:**
- Create: `pyproject.toml`, `LICENSE`, `.gitignore`, `.gitattributes`, `.github/workflows/ci.yml`, `src/agent_jit/__init__.py`, `src/agent_jit/py.typed`, `src/agent_jit/ir.py`, `src/agent_jit/tools.py`
- Test: `tests/unit/test_tools.py`

**Interfaces — Produces:**
- `ir.py`: `Effect = Literal["read","write","irreversible"]`; `ToolCallReq(id: str, name: str, args: Mapping[str, Any])`; `Message(role: Literal["user","assistant","tool"], content: str, tool_calls: tuple[ToolCallReq, ...] = (), tool_call_id: str | None = None)`; `Reply(content: str, tool_calls: tuple[ToolCallReq, ...] = (), tokens: int = 0)`; `TraceStep(index: int, tool: str, args: Mapping[str, Any], result: Any, effect: Effect, ok: bool)`; `Trace(run_id: str, request: str, steps: tuple[TraceStep, ...], answer: str, tokens: int, success: bool | None)`; exceptions `ToolRejected`, `OutcomeUnknown`, `Refusal`.
- `tools.py`: `ToolSpec(name: str, schema: Mapping[str, Any], effect: Effect = "write", idempotency_param: str | None = None)`; protocol `ToolCaller` with `specs() -> tuple[ToolSpec, ...]`, `spec(name: str) -> ToolSpec`, `async call(name: str, args: Mapping[str, Any]) -> Any`; `ToolRegistry(ToolCaller)` with `register(name: str, fn: Callable[..., Awaitable[Any]], schema: Mapping[str, Any], effect: Effect = "write", idempotency_param: str | None = None) -> None`; protocol `LLMClient` with `async complete(messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Reply`.
- Agent type (in `tools.py`): `Agent = Callable[[str, LLMClient, ToolCaller, Sequence[Message]], Awaitable[str]]`. Empty history means a fresh run; non-empty history is the whole conversation including the user message.

- [ ] **Step 1: Write the failing tests**

```python
async def test_unannotated_tool_is_write():
    reg = ToolRegistry()
    reg.register("t", noop, {})
    assert reg.spec("t").effect == "write"


async def test_unknown_and_duplicate_tools_raise():
    reg = ToolRegistry()
    with pytest.raises(KeyError):
        await reg.call("missing", {})
    reg.register("t", noop, {})
    with pytest.raises(ValueError):
        reg.register("t", noop, {})
```

- [ ] **Step 2:** `git init` is done already. Create a venv, `pip install -e ".[dev]"`, run `pytest`. Expected: FAIL (import error).
- [ ] **Step 3:** Implement the interfaces. `pyproject.toml`: `asyncio_mode = "auto"`, extra `dev`. `.gitignore` includes `*.sqlite`, `.agent_jit/`, `.venv/`. `.gitattributes`: `* text=auto eol=lf`.
- [ ] **Step 4:** Run `ruff check . && mypy --strict src tests && pytest`. Expected: PASS.
- [ ] **Step 5:** Commit `feat: scaffold package, IR and tool registry`; push; check CI is green with `gh run watch`.

### Task 3: Recorder and trace store

**Files:** Create: `src/agent_jit/tracer.py`, `src/agent_jit/store.py`; Test: `tests/unit/test_recording.py`

**Interfaces:**
- Consumes: Task 2 types.
- Produces: `RecordingLLM(inner: LLMClient)` with `.tokens: int`, `.calls: int`; `RecordingTools(inner: ToolCaller)` with `.steps: tuple[TraceStep, ...]`; `TraceStore(path: str | Path)` with `save(trace: Trace) -> None` and `successful() -> tuple[Trace, ...]`.

- [ ] **Step 1: Write the failing tests**

```python
async def test_steps_and_tokens_are_recorded(registry, llm):
    tools, rec = RecordingTools(registry), RecordingLLM(llm)
    await tools.call("get_order", {"order_id": "8821"})
    await rec.complete([], [])
    assert tools.steps[0].tool == "get_order" and tools.steps[0].ok
    assert (rec.calls, rec.tokens) == (1, 10)


async def test_rejected_call_is_recorded_as_not_ok_and_reraised(registry):
    ...
    # with pytest.raises(ToolRejected); tools.steps[0].ok is False


def test_store_round_trips_only_successful(tmp_path, trace):
    store = TraceStore(tmp_path / "t.sqlite")
    store.save(trace)
    store.save(replace(trace, run_id="b", success=False))
    assert store.successful() == (trace,)


def test_non_json_result_raises(tmp_path, trace_with_object_result):
    with pytest.raises(TypeError):
        TraceStore(tmp_path / "t.sqlite").save(trace_with_object_result)
```

- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement. One `traces` table, trace stored as JSON, parameterized queries. Results are deep-copied when recorded. Shared fixtures go in `tests/conftest.py`.
- [ ] **Step 4:** Run the three checks. Expected: PASS.
- [ ] **Step 5:** Commit `feat: record and store traces`.

### Task 4: Provenance

**Files:** Create: `src/agent_jit/provenance.py`; Test: `tests/unit/test_provenance.py`

**Interfaces — Produces:**
- `Param(name: str, kind: Literal["str","int","float"], transform: str = "identity")`
- `FromStep(step: int, path: tuple[str | int, ...], transform: str = "identity")`
- `Const(value: Any)`; `Binding = Param | FromStep | Const`
- `StepBinding(tool: str, effect: Effect, args: Mapping[str, Binding])`
- `bind_arguments(traces: Sequence[Trace]) -> tuple[StepBinding, ...]` (raises `Refusal`)
- `TRANSFORMS: Mapping[str, Callable[[Any], Any]]` with keys `identity`, `to_int`, `to_str`, `strip`, `lower`, `upper`, `iso_date` (first 10 characters of an ISO datetime)
- `extract(value: Any, path: tuple[str | int, ...]) -> Any`

Rules: for each argument, try request, then earlier step outputs (earliest first), then constant. A binding must reproduce the value in **every** trace. Request matches need at least 3 characters and non-alphanumeric boundaries on both sides. Booleans and `None` can only be constants. A constant needs at least 2 traces.

- [ ] **Step 1: Write the failing tests.** `make_trace(request, *steps)` is a conftest helper.

```python
def test_request_value_becomes_param_and_output_value_becomes_dependency(two_refunds):
    s0, s1 = bind_arguments(two_refunds)
    assert s0.args["order_id"] == Param("order_id", "str")
    assert s1.args["amount"] == FromStep(0, ("amount",))


def test_substring_of_a_longer_token_is_not_provenance():
    traces = [
        make_trace("order 8821", ("f", {"x": "821"}, {})),
        make_trace("order 7730", ("f", {"x": "730"}, {})),
    ]
    with pytest.raises(Refusal, match="x"):
        bind_arguments(traces)


def test_value_equal_everywhere_is_const(two_refunds_with_reason):
    assert bind_arguments(two_refunds_with_reason)[1].args["reason"] == Const("damaged")


def test_ungrounded_varying_argument_refuses(): ...  # Refusal names tool and argument
def test_differing_tool_sequences_refuse(): ...  # Refusal
def test_int_argument_from_request_uses_to_int(): ...  # Param("order_id","int","to_int")
```

- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. A `Param` takes the argument's name; a clash between different values gets `_2`, `_3`. The same value used twice reuses one parameter. For a request match, the candidate text in each trace is the argument value as a string.
- [ ] **Step 4:** Checks pass.
- [ ] **Step 5:** Commit `feat: bind arguments to their provenance`.

### Task 5: Slicer

**Files:** Create: `src/agent_jit/slicer.py`; Test: `tests/unit/test_slicer.py`

**Interfaces — Produces:** `slice_trace(trace: Trace) -> Trace` (kept steps re-indexed from 0).

Decision, stricter than `PLAN.md` section 4: a read **before** any mutating step is never removed, because it may be the check that made the write safe. Removable: calls with `ok=False` that were reads, and reads after the last mutating step whose values appear in neither the answer nor a later kept argument. In a trace with no mutating step, keep reads that feed the answer or a later kept argument.

- [ ] **Step 1: Write the failing tests**

```python
def test_check_only_read_before_write_is_kept():
    t = make_trace(
        "refund 8821",
        ("check_eligibility", {"order_id": "8821"}, {"eligible": True}, "read"),
        ("refund", {"order_id": "8821"}, {"status": "ok"}, "write"),
        answer="done",
    )
    assert [s.tool for s in slice_trace(t).steps] == ["check_eligibility", "refund"]


def test_unused_read_after_last_write_is_removed(): ...
def test_failed_read_is_removed_and_indexes_are_contiguous(): ...
def test_failed_write_is_kept(): ...
```

- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement as one backward pass.
- [ ] **Step 4:** Checks pass.
- [ ] **Step 5:** Commit `feat: slice dead reads without dropping pre-write checks`.

### Task 6: Guards

**Files:** Create: `src/agent_jit/guards.py`; Test: `tests/unit/test_guards.py`

**Interfaces — Produces:**
- `Guard(step: int, path: tuple[str | int, ...], kind: Literal["type","non_null","non_empty","equals","length","sign","format"], expected: Any)`
- `synthesize(traces: Sequence[Trace]) -> tuple[Guard, ...]`
- `check(guard: Guard, result: Any) -> bool` (a missing path is `False`)

Values: `type` expects the type name; `sign` expects -1, 0 or 1; `format` is one of `uuid`, `email`, `iso_date`, `digits`. `equals` applies to a bool, or a string of at most 32 characters with no digits, identical in all traces. `length` applies to a list with the same length in all traces. `equals` and `length` are emitted for every step up to and including the last mutating step, so a write's own result status is checked.

- [ ] **Step 1: Write the failing tests**

```python
def test_constant_status_before_write_becomes_equality(two_refunds):
    guards = synthesize(two_refunds)
    g = next(g for g in guards if g.path == ("status",) and g.step == 0 and g.kind == "equals")
    assert g.expected == "delivered"
    assert not check(g, {"status": "cancelled"})
    assert not check(g, {})


def test_varying_number_gets_type_and_sign_not_equality(two_refunds):
    kinds = {g.kind for g in synthesize(two_refunds) if g.path == ("amount",)}
    assert kinds == {"type", "non_null", "sign"}


def test_bool_is_not_an_int(): ...  # type guard "int" rejects True
def test_empty_list_fails_non_empty(): ...
```

- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. Walk dicts by key and lists by index 0 only; use exact `type(v).__name__`.
- [ ] **Step 4:** Checks pass.
- [ ] **Step 5:** Commit `feat: synthesize conservative guards`.

### Task 7: Journal and dedupe

**Files:** Create: `src/agent_jit/journal.py`; Test: `tests/unit/test_journal.py`, `tests/property/test_no_double_write.py`

**Interfaces — Produces:** `Journal(path: str | Path)` with `status(run_id: str, tool: str, args: Mapping[str, Any]) -> Literal["pending","done","failed","unknown"] | None`; `JournaledTools(inner: ToolCaller, journal: Journal, run_id: str)` implementing `ToolCaller`, with `start_replay() -> None`.

Behavior: reads pass through. A mutating call commits `pending` before executing. `ToolRejected` → `failed`, re-raised. Any other `BaseException` → `unknown`; `Exception` is re-raised as `OutcomeUnknown`, cancellation is re-raised as itself. After any `unknown` or leftover `pending` in a run, every further mutating call raises `OutcomeUnknown`. In replay mode a `done` call with identical canonical JSON arguments returns the stored result without executing; outside replay it executes. With `idempotency_param`, add a key `"{run_id}:{sequence}"` and retry once with the same key before marking `unknown`.

- [ ] **Step 1: Write the failing tests**

```python
async def test_replay_returns_stored_result_without_executing(tools, counter):
    await tools.call("refund", {"order_id": "1"})
    tools.start_replay()
    assert await tools.call("refund", {"order_id": "1"}) == {"status": "ok"}
    assert counter["refund"] == 1


async def test_identical_calls_outside_replay_both_execute(tools, counter): ...  # count 2


async def test_timeout_is_unknown_and_blocks_all_further_writes(tools, counter):
    with pytest.raises(OutcomeUnknown):
        await tools.call("flaky_write", {})
    with pytest.raises(OutcomeUnknown):
        await tools.call("flaky_write", {})
    with pytest.raises(OutcomeUnknown):
        await tools.call("refund", {"order_id": "1"})
    assert counter == {"flaky_write": 1}


async def test_cancelled_write_is_unknown(tools): ...
async def test_rejected_write_may_be_retried(tools, counter): ...
async def test_idempotent_tool_retries_once_with_same_key(tools): ...
```

Property test: for any sequence of calls over 3 argument values, with any prefix executed before `start_replay()`, no (tool, args) pair done before replay executes again during replay.

- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. Canonical form: `json.dumps(args, sort_keys=True, separators=(",", ":"))`.
- [ ] **Step 4:** Checks pass.
- [ ] **Step 5:** Commit `feat: write-ahead journal with replay dedupe`.

### Task 8: Compiler

**Files:** Create: `src/agent_jit/compiler.py`; Test: `tests/unit/test_compiler.py`

**Interfaces:**
- Consumes: `bind_arguments`, `slice_trace`, `synthesize`.
- Produces: `CompiledSkill(name: str, params: tuple[Param, ...], source: str, tools: tuple[str, ...], has_template: bool, example_request: str)`; `compile_skill(traces: Sequence[Trace], name: str, min_support: int = 2) -> CompiledSkill`; `load_skill(skill: CompiledSkill) -> Callable[..., Awaitable[str | None]]`.

Generated shape (guards are literal, so a reviewer can read them; `ctx` comes from Task 9 and is duck-typed):

```python
from agent_jit.guards import Guard

GUARDS = (Guard(0, ("status",), "equals", "delivered"),)


async def run(ctx, *, order_id):
    s0 = await ctx.call(0, "get_order", {"order_id": order_id}, GUARDS)
    s1 = await ctx.call(
        1,
        "refund_order",
        {"order_id": order_id, "amount": ctx.get(s0, ("amount",), "identity")},
        GUARDS,
    )
    return (
        "Refunded "
        + str(ctx.get(s0, ("amount",), "identity"))
        + " for order "
        + str(order_id)
        + "."
    )
```

A parameter with a non-identity transform is emitted as `ctx.get(name, (), 'to_int')`. Refuse when: fewer than `min_support` traces; any trace not `success is True`; sliced tool sequences differ; any step `irreversible`; no steps; binding fails; `name` or an argument name is not an identifier where one is required. The template replaces grounded values in the first answer and must reproduce every trace's answer exactly; otherwise `run` returns `None` and `has_template` is `False`.

- [ ] **Step 1: Write the failing tests**

```python
def test_compiles_and_runs_with_new_input(two_refunds, fake_ctx):
    skill = compile_skill(two_refunds, "refund")
    answer = await load_skill(skill)(fake_ctx, order_id="9001")
    assert fake_ctx.calls[1] == ("refund_order", {"order_id": "9001", "amount": 75})
    assert answer == "Refunded 75 for order 9001."


def test_hostile_strings_stay_data(fake_ctx):
    evil = "'); __import__('os').system('echo pwned') #\n\"\"\""
    skill = compile_skill(two_traces_with_constant(evil), "s")
    await load_skill(skill)(fake_ctx, order_id="9001")
    assert fake_ctx.calls[-1][1]["note"] == evil


@pytest.mark.parametrize("case", ["one_trace", "failed_trace", "irreversible", "no_steps"])
def test_refusals(case): ...  # pytest.raises(Refusal)


def test_free_text_answer_has_no_template(): ...  # has_template is False, run returns None
```

- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. Every value goes into the source through `repr()`; non-JSON constants refuse. Check output with `ast.parse`. Guard `expected` values are JSON scalars.
- [ ] **Step 4:** Checks pass.
- [ ] **Step 5:** Commit `feat: compile traces to guarded Python`.

### Task 9: Runtime

**Files:** Create: `src/agent_jit/runtime.py`; Test: `tests/unit/test_runtime.py`

**Interfaces:**
- Consumes: `load_skill`, `check`, `extract`, `TRANSFORMS`, `ToolCaller`.
- Produces: `GuardViolation(Exception)` with `.guard`; `Context(tools: ToolCaller)` with `async call(index, tool, args, guards) -> Any`, `get(result, path, transform) -> Any`, `.done: tuple[TraceStep, ...]`; `ExecResult(answer: str | None, steps: tuple[TraceStep, ...], failure: str | None)`; `async execute(skill, params: Mapping[str, Any], tools: ToolCaller) -> ExecResult`; `synthetic_history(request: str, steps: Sequence[TraceStep]) -> tuple[Message, ...]`.

`GuardViolation`, a missing path, a transform error and `ToolRejected` set `failure`. `OutcomeUnknown` propagates: no fallback. The step whose guard failed **was executed**, so it is in `steps` and in the history. A rejected step appears with its error as the tool result. Call ids are `jit_{index}`.

- [ ] **Step 1: Write the failing tests**

```python
async def test_guard_failure_stops_before_next_tool(skill, cancelled_tools, counter):
    result = await execute(skill, {"order_id": "9001"}, cancelled_tools)
    assert result.failure and counter == {"get_order": 1}
    assert [s.tool for s in result.steps] == ["get_order"]


def test_history_pairs_every_call_with_a_result(steps):
    h = synthetic_history("refund 9001", steps)
    assert [m.role for m in h] == ["user", "assistant", "tool", "assistant", "tool"]
    assert h[2].tool_call_id == h[1].tool_calls[0].id == "jit_0"


async def test_outcome_unknown_propagates(skill, timing_out_tools): ...
```

- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Checks pass.
- [ ] **Step 5:** Commit `feat: execute skills and build fallback history`.

### Task 10: Router

**Files:** Create: `src/agent_jit/router.py`; Test: `tests/unit/test_router.py`

**Interfaces — Produces:** `Route(skill: CompiledSkill, params: Mapping[str, Any])`; `async route(llm: LLMClient, request: str, skills: Sequence[CompiledSkill]) -> tuple[Route | None, int]` (the int is tokens used; zero skills means no LLM call).

The LLM must answer `{"skill": "<name>" | null, "params": {...}}`; the prompt lists each skill's name, example request and parameters. Return `None` for bad JSON, unknown skill, missing or extra parameters, wrong kind, or a parameter whose text does not appear in the request with the Task 4 boundary rule.

- [ ] **Step 1: Write the failing tests**

```python
async def test_invented_parameter_is_rejected(skill):
    llm = FixedLLM('{"skill": "refund", "params": {"order_id": "1234"}}', tokens=20)
    assert await route(llm, "refund order 8821", [skill]) == (None, 20)


@pytest.mark.parametrize(
    "content",
    [
        "nonsense",
        "[]",
        '{"skill": "x", "params": {}}',
        '{"skill": "refund", "params": {}}',
        '{"skill": null, "params": {}}',
    ],
)
async def test_bad_replies_give_no_route(skill, content): ...


async def test_valid_route(skill): ...
async def test_no_skills_means_no_llm_call(): ...
```

- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Checks pass.
- [ ] **Step 5:** Commit `feat: route requests with validated parameters`.

### Task 11: `AgentJIT` facade

**Files:** Create: `src/agent_jit/core.py`; Modify: `src/agent_jit/__init__.py`; Test: `tests/unit/test_core.py`

**Interfaces — Produces:** `AgentJIT(db_path: str | Path, min_support: int = 2, skills_dir: str | Path = ".agent_jit/skills")`; `wrap(agent: Agent, llm: LLMClient, tools: ToolCaller, success_check: Callable[[Trace], bool] | None = None) -> Wrapped`; `async Wrapped.run(request: str) -> RunResult`; `RunResult(answer: str, path: Literal["plain","compiled","fallback"], inner_llm_calls: int, router_tokens: int, inner_tokens: int, phrasing_tokens: int)`; `Wrapped.refusals: tuple[str, ...]`.

Flow: route → no route: plain run, record, save, then compile the group (key: sliced tool names) once it has `min_support` successes → route: `execute`; on `failure` call `start_replay()` and run the agent with `synthetic_history`. Without `success_check`, `success` is `None` and nothing compiles. A skill with no template makes one tool-less LLM call over the synthetic history to phrase the answer. Compiled skills are written to `skills_dir/<name>.py`, names `skill_1`, `skill_2`. Skills live for the lifetime of the object. Fallback runs are not used for compiling in this milestone.

- [ ] **Step 1: Write the failing tests**

```python
async def test_third_run_is_compiled(wrapped):
    assert (await wrapped.run("Refund order 8821")).path == "plain"
    assert (await wrapped.run("Refund order 7730")).path == "plain"
    third = await wrapped.run("Refund order 9001")
    assert (third.path, third.inner_llm_calls) == ("compiled", 0)


async def test_no_success_check_never_compiles(unchecked): ...  # third path == "plain"
async def test_refusal_is_reported(wrapped_irreversible): ...  # refusals non-empty
async def test_answer_without_template_uses_one_phrasing_call(freeform):
    ...
    # path "compiled", inner_llm_calls 0, phrasing_tokens > 0
```

- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. Each run gets `uuid4().hex` and wraps tools as `RecordingTools(JournaledTools(tools, journal, run_id))`. The journal uses the same SQLite file as the store.
- [ ] **Step 4:** Checks pass.
- [ ] **Step 5:** Commit `feat: add AgentJIT facade`.

### Task 12: Toy demo

**Files:** Create: `src/agent_jit/demo.py`; Modify: `README.md`; Test: `tests/unit/test_demo.py`

**Interfaces — Produces:** `async run_demo(workdir: Path) -> DemoReport(results: tuple[RunResult, ...], refunds: Mapping[str, int], emails: Mapping[str, int])`; `main() -> None` so `python -m agent_jit.demo` works with no API key.

Tools: `get_order` (read), `get_customer` (read), `search_orders` (read), `refund_order` (write), `send_email` (write). The mock LLM is a deterministic policy over the message history. Orders: 8821 (amount 125), 7730 (amount 340), 9001 (amount 275) are `delivered`; 9002's refund returns `pending_review`; 9003 is `cancelled`. Five runs in that order. Each order has a different customer email, so no equality guard forms on it; `send_email` has a constant subject.

- [ ] **Step 1: Write the failing test**

```python
async def test_demo_story(tmp_path):
    r = await run_demo(tmp_path)
    assert [x.path for x in r.results] == ["plain", "plain", "compiled", "fallback", "fallback"]
    assert r.results[2].inner_llm_calls == 0
    assert r.refunds == {"8821": 1, "7730": 1, "9001": 1, "9002": 1}
    assert "9003" not in r.refunds and "9002" not in r.emails
```

On 9002 the guard fails after the refund ran, and the mock LLM deliberately asks for the refund again; the journal must answer without executing.

- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. `main` prints one line per run (path, inner LLM calls, writes performed) and the generated skill source.
- [ ] **Step 4:** Run checks and `python -m agent_jit.demo`. Expected: PASS; five lines matching the test.
- [ ] **Step 5:** In `README.md` replace the status line with what milestone 1 does, add the demo command and a "Limits" list (not exactly-once; different-argument repeats not caught; unread conditions not guarded; no branches yet). No numbers. Commit `feat: add end-to-end toy demo`; push; CI green.
