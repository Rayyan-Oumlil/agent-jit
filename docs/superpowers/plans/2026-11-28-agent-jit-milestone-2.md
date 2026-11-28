# agent-jit Milestone 2: Invalidation, Cost Gates, Branches, Chaos Tests

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A compiled skill stops being used when its tools change or it keeps failing, is only compiled when it saves tokens, can branch on a guardable value, and the runtime survives injected tool faults without a double write.

**Architecture:** Builds on milestone 1 (`milestone-1` branch, plan `2026-11-28-agent-jit-milestone-1.md`). Tool schemas get hashes that travel with traces and skills; a `CircuitBreaker` and an ROI check sit in the `Wrapped` facade; families of groups that share a first tool compile into one branched skill or are refused; chaos tests drive the whole stack.

**Tech Stack:** unchanged (Python 3.11+, standard library at runtime; pytest, pytest-asyncio, Hypothesis, ruff, mypy --strict).

**Spec:** `docs/superpowers/specs/2026-11-28-agent-jit-design.md` (sections "Branches and transforms", "Generated code", "Costs"). Plan 1 left these open; this plan settles them. Read `CLAUDE.md` and `docs/prior-work-notes.md` too.

This is plan 2 of 3. Plan 3: week-1 AppWorld checks (report to the owner before building the adapter), adapters, baselines, evaluation, results.

## Global Constraints

- Everything in plan 1's Global Constraints still holds: Python 3.11+, src layout, `ruff check`, `mypy --strict src tests`, `pytest` green at every commit, CI on 3.11 and 3.12, Apache-2.0, async public API, unannotated tools are `write`, `irreversible` never compiled, no API spend (mock LLMs only), no number in a doc unless a committed script produced it, plain commit messages with no AI attribution, push after each task.
- The compiler itself calls no LLM, so `compile_tokens` is always 0 in this milestone and is reported as such.
- Circuit breaker defaults from the spec: more than half of the last 10 runs fell back, minimum 5 runs, configurable.
- ROI gate from the spec: compile when the mean inner-loop tokens of the grouped traces exceed the estimated router tokens.
- Work on branch `milestone-2` (cut from `milestone-1`). Do not merge to `main` without the owner's approval; `milestone-1` is merged by the owner first or this branch is rebased onto main.

## Review Focus

1. A tool's schema, effect or idempotency parameter changes between runs: the skill is never routed again and none of its tools runs; traces recorded under the old schema never feed a new compile (Tasks 1, 7).
2. A skill that falls back repeatedly is switched off: not before 5 runs, not on 50% exactly, and a disabled skill never runs a tool (Tasks 2, 7).
3. A branched skill meets a discriminator value it never saw: no branch step runs and the run falls back (Tasks 5, 6, 7).
4. Traces with zero or unknown token counts (mock LLMs report 0): never compiled by the ROI gate, and never a division by zero (Task 3).
5. Injected faults (dropped keys, changed types, empty lists, 429 on reads, 500 on writes): a run either returns an answer or raises `OutcomeUnknown`; no mutating call executes twice (Task 8).

---

## File Structure

| File (under `src/agent_jit/`) | Responsibility |
|---|---|
| `tools.py` (modify) | `schema_hash` |
| `ir.py` (modify) | `Trace.schemas` |
| `stats.py` (new) | `CircuitBreaker`, `RunStats`, `StatsBook` |
| `roi.py` (new) | `worth_compiling` |
| `provenance.py` (modify) | `get_transform`, prefix removal binding |
| `journal.py` (modify) | numeric canonicalization |
| `branches.py` (new) | `Discriminator`, `find_discriminator` |
| `compiler.py` (modify) | schema hashes in skills, `skill_is_current`, `compile_branched` |
| `runtime.py` (modify) | `Context.fail`, use `get_transform` |
| `core.py` (modify) | stale, tripped and ROI handling; families; incremental groups |

---

### Task 1: Schema hashes on tools, traces and skills

**Files:** Modify: `src/agent_jit/tools.py`, `ir.py`, `store.py`, `compiler.py`, `core.py`; Test: `tests/unit/test_schema_hash.py`

**Interfaces — Produces:**
- `tools.schema_hash(spec: ToolSpec) -> str`: first 16 hex characters of the SHA-256 of `json.dumps({"name", "schema", "effect", "idempotency_param"}, sort_keys=True)`. Changing the schema, effect or idempotency parameter changes it; dict key order does not.
- `Trace.schemas: Mapping[str, str] = {}` (new last field with a default; `TraceStore` saves it and reads rows without it as `{}`).
- `CompiledSkill.schema_hashes: Mapping[str, str]` (new last field, default `{}`); `compile_skill(traces, name, min_support=2, specs: Sequence[ToolSpec] = ())` records `schema_hash` of each used tool found in `specs`; the source gains a literal `SCHEMA_HASHES = {...}` line (allowed by `validate_source`).
- `compiler.skill_is_current(skill: CompiledSkill, specs: Sequence[ToolSpec]) -> bool`: every tool of the skill is in `specs` and its hash matches; a skill with empty `schema_hashes` is never current.

- [ ] **Step 1: Write the failing tests**

```python
def test_hash_changes_with_schema_effect_and_idempotency_but_not_key_order(): ...
def test_skill_is_current_until_a_tool_schema_changes(two_refunds, specs): ...   # False after change
def test_skill_is_not_current_when_a_tool_disappears(two_refunds, specs): ...
def test_store_round_trips_schemas_and_reads_old_rows(tmp_path, trace): ...      # row without "schemas" -> {}
def test_source_carries_the_hashes_and_still_validates(two_refunds, specs): ...  # "SCHEMA_HASHES" in source
```

- [ ] **Step 2:** Run them. Expected: FAIL (import error).
- [ ] **Step 3:** Implement. `Wrapped._run_plain` fills `Trace.schemas` from `self._tools.spec(step.tool)` for each step's tool.
- [ ] **Step 4:** `ruff check . && mypy --strict src tests && pytest`. Expected: PASS.
- [ ] **Step 5:** Commit `feat: hash tool schemas and record them with traces and skills`; push.

### Task 2: Stats and circuit breaker

**Files:** Create: `src/agent_jit/stats.py`; Test: `tests/unit/test_stats.py`

**Interfaces — Produces:**
- `CircuitBreaker(window: int = 10, min_runs: int = 5, max_fallback_rate: float = 0.5)` with `record(skill: str, fell_back: bool) -> None` and `tripped(skill: str) -> bool`. Tripped means at least `min_runs` recorded and a fallback rate strictly greater than `max_fallback_rate` over the last `window` runs. Once tripped it stays tripped.
- `RunStats(plain: int, compiled: int, fallback: int, router_tokens: int, inner_tokens: int, phrasing_tokens: int, compile_tokens: int)` (frozen); `StatsBook.add(result: RunResult) -> None`; `StatsBook.snapshot() -> RunStats`. `compile_tokens` is always 0.

- [ ] **Step 1: Write the failing tests**

```python
def test_not_tripped_below_min_runs(): ...                    # 4 fallbacks in 4 runs
def test_exactly_half_does_not_trip(): ...                    # 5 of 10
def test_more_than_half_trips_and_stays_tripped(): ...        # 6 of 10, then successes
def test_only_the_last_window_counts(): ...                   # 20 runs, early fallbacks scroll out
def test_skills_are_tracked_independently(): ...
def test_invalid_configuration_raises(): ...                  # window < 1, min_runs < 1, rate outside [0, 1]
def test_stats_book_sums_every_token_category(): ...
```

- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement with `collections.deque(maxlen=window)` per skill.
- [ ] **Step 4:** Checks pass.
- [ ] **Step 5:** Commit `feat: add stats and circuit breaker`; push.

### Task 3: ROI gate

**Files:** Create: `src/agent_jit/roi.py`; Test: `tests/unit/test_roi.py`

**Interfaces — Produces:** `DEFAULT_ROUTER_TOKENS = 150` (a configurable default, not a measurement; the README says so); `worth_compiling(traces: Sequence[Trace], router_tokens: int) -> bool`: true when the mean of `Trace.tokens` is strictly greater than `router_tokens`; false for no traces, `router_tokens < 0` raises `ValueError`.

- [ ] **Step 1: Write the failing tests**

```python
def test_compiles_when_mean_tokens_exceed_the_router_estimate(): ...
def test_equal_does_not_compile(): ...
def test_zero_token_traces_never_compile(): ...         # mock LLMs report 0
def test_no_traces_is_false_and_negative_estimate_raises(): ...
```

- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Checks pass.
- [ ] **Step 5:** Commit `feat: add ROI gate`; push.

### Task 4: Prefix removal and numeric canonicalization

**Files:** Modify: `src/agent_jit/provenance.py`, `runtime.py`, `router.py`, `journal.py`; Test: `tests/unit/test_provenance.py`, `tests/unit/test_router.py`, `tests/unit/test_journal.py`

**Interfaces — Produces:**
- `provenance.get_transform(name: str) -> Callable[[Any], Any]`: the entry of `TRANSFORMS`, or for `"removeprefix:<P>"` a function that strips the exact prefix `<P>` from a string and raises `ValueError` when it is absent. Unknown names raise `KeyError`. `Context.get` and the router use it.
- A request token such as `ORD-9001` with argument `"9001"` in every trace, with the same prefix (`[A-Za-z]{1,8}` followed by one of `-_#`) in every trace, binds to `Param(name, "str", "removeprefix:ORD-")`. The router validates the whole token (`ORD-9001`) against the request with the usual boundary rule, then passes it unchanged; the skill strips the prefix.
- `journal.canonical`: an integral float (`125.0`) is written as the int `125`; booleans untouched.

- [ ] **Step 1: Write the failing tests**

```python
def test_prefixed_request_token_binds_with_removeprefix(): ...        # requests "refund ORD-8821", "refund ORD-7730"
def test_different_prefixes_across_traces_do_not_bind(): ...          # ORD- and INV-: Refusal
def test_removeprefix_transform_fails_loudly_without_the_prefix(): ...
async def test_router_accepts_the_full_prefixed_token_only(): ...     # "ORD-9001" ok; "9001" is not a param value here
def test_canonical_treats_125_and_125_point_0_as_the_same_call(): ... # and True != 1
async def test_replay_blocks_a_float_spelling_of_an_int_argument(): ...
```

- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. The prefix search runs only after the plain identity search fails, and only for string arguments of at least 3 characters.
- [ ] **Step 4:** Checks pass.
- [ ] **Step 5:** Commit `feat: bind prefixed ids and canonicalize numeric arguments`; push.

### Task 5: Branch discriminators

**Files:** Create: `src/agent_jit/branches.py`; Test: `tests/unit/test_branches.py`

**Interfaces — Produces:** `Discriminator(step: int, path: tuple[str | int, ...], values: Mapping[tuple[str, ...], str])` (frozen; `values` maps a group's tool-name sequence to the value that selects it) and `find_discriminator(groups: Sequence[Sequence[Trace]]) -> Discriminator | None`. Each group is a list of sliced traces with one tool sequence. `None` unless: all sequences are equal up to a first differing index `split` and none ends before `split` is reached by all of them (a strict-prefix relation is never separable); some step `j < split` and path exist where the value is a bool or a string of at most 32 characters without digits, equal in every trace of a group, and different between groups.

- [ ] **Step 1: Write the failing tests**

```python
def test_status_field_separates_two_groups(): ...                 # {"kind":"refund"} vs {"kind":"exchange"}
def test_value_varying_inside_a_group_is_not_a_discriminator(): ...
def test_same_value_in_both_groups_is_not_a_discriminator(): ...
def test_numeric_or_digit_strings_are_not_discriminators(): ...
def test_strict_prefix_groups_are_never_separable(): ...          # [a] vs [a, b]
def test_three_groups_need_three_distinct_values(): ...
def test_failed_prefix_steps_are_ignored(): ...
```

- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement; scan paths with the same walker rules as guards (dict keys, list index 0).
- [ ] **Step 4:** Checks pass.
- [ ] **Step 5:** Commit `feat: find branch discriminators`; push.

### Task 6: Branched compilation

**Files:** Modify: `src/agent_jit/compiler.py`, `runtime.py`; Test: `tests/unit/test_compiler_branches.py`

**Interfaces:**
- Consumes: `find_discriminator`, `bind_arguments`, `synthesize`, `slice_trace`.
- Produces: `compile_branched(groups: Sequence[Sequence[Trace]], name: str, min_support: int = 2, specs: Sequence[ToolSpec] = ()) -> CompiledSkill`; `Context.fail(message: str) -> NoReturn` raising `ExecFailure`; `validate_source` accepts `if`/`elif` on `ctx.get(...) == <literal>` and an expression statement `ctx.fail(<str literal>)`.

Generated shape: shared steps first (guards `GUARDS_P` from the prefix steps of all groups together), then `if ctx.get(sJ, path, 'identity') == 'refund':` with that branch's steps (guards `GUARDS_<k>`), its return, then `elif`, and a final `ctx.fail('unknown branch value')` followed by `return None`. Parameters must be identical across groups or `Refusal("branches disagree on parameters")`. Every group needs at least `min_support` traces. `has_template` is true only if every branch has a template.

- [ ] **Step 1: Write the failing tests**

```python
async def test_each_branch_runs_its_own_steps(fake_ctx): ...                # refund vs exchange traces
async def test_unseen_discriminator_value_runs_no_branch_step_and_fails(fake_ctx): ...
def test_branches_that_disagree_on_parameters_refuse(): ...
def test_group_below_min_support_refuses(): ...
def test_no_discriminator_refuses_with_the_reason(): ...
def test_tampered_branch_source_is_refused_at_load_time(): ...
def test_hostile_discriminator_value_stays_data(): ...                      # quotes and newlines in a category name
```

- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. Guards for prefix steps come from the prefix of all traces together; guards for a branch's later steps come from that group alone. Branch step indexes continue after the prefix.
- [ ] **Step 4:** Checks pass.
- [ ] **Step 5:** Commit `feat: compile branched skills`; push.

### Task 7: Facade integration

**Files:** Modify: `src/agent_jit/core.py`; Test: `tests/unit/test_core_m2.py`

**Interfaces — Produces:**
- `AgentJIT(db_path, min_support=2, skills_dir=".agent_jit/skills", router_token_estimate: int | None = None, breaker: CircuitBreaker | None = None)`; `None` estimate means the mean of router tokens seen so far, or `DEFAULT_ROUTER_TOKENS` before any.
- `Wrapped.stats -> RunStats`, `Wrapped.disabled -> tuple[str, ...]` (reason per switched-off skill: stale schema or tripped breaker), `Wrapped.skipped -> tuple[str, ...]` (groups the ROI gate declined).

Behavior: only skills that are current and not tripped are offered to the router. Only traces whose `schemas` match the current tool hashes feed compilation. A group is compiled only if `worth_compiling` holds. Groups are kept in memory (loaded from the store once, then appended), not re-sliced every run. Groups whose first tool is the same form a family: with two or more qualifying groups, a discriminator gives one branched skill replacing the family's skills; without one, groups whose sequence is a strict prefix of another's are refused as ambiguous and the rest compile separately. Every `RunResult` goes to `StatsBook`; compiled and fallback runs go to the breaker.

- [ ] **Step 1: Write the failing tests**

```python
async def test_schema_change_stops_routing_and_old_traces_do_not_recompile(tmp_path): ...
async def test_tripped_skill_is_not_offered_to_the_router(tmp_path): ...
async def test_roi_gate_skips_zero_token_runs_and_reports_why(tmp_path): ...
async def test_two_request_kinds_become_one_branched_skill(tmp_path): ...
async def test_strict_prefix_group_is_refused_as_ambiguous(tmp_path): ...
async def test_stats_split_router_inner_and_phrasing_tokens(tmp_path): ...
async def test_groups_are_not_resliced_on_every_run(tmp_path, monkeypatch): ...  # slice_trace call count
```

- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement. Use a fresh skill name per (re)compile; remove the replaced skill files best-effort.
- [ ] **Step 4:** Checks pass; milestone 1's `test_core.py` and `test_demo.py` still pass unchanged (the mock LLM reports tokens, so the ROI gate lets the demo compile).
- [ ] **Step 5:** Commit `feat: invalidate, gate, break and branch in the facade`; push.

### Task 8: Chaos and schema tests

**Files:** Create: `tests/chaos/__init__.py`, `tests/chaos/test_faults.py`, `tests/property/test_history_schema.py`

Faults are injected into the toy shop's tools after a skill is compiled: a dropped key in `get_order`, `amount` changed to a string, an empty dict, a `ToolRejected` (429) and a `TimeoutError` (500) on a read, a `TimeoutError` on the refund, a schema change between runs.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("fault", [...])
async def test_a_fault_never_causes_a_second_refund_and_never_raises_other_errors(fault): ...
    # outcome is an answer or OutcomeUnknown; refunds per order <= 1; no write after a failed guard
async def test_schema_change_mid_stream_falls_back_to_the_plain_agent(): ...

@given(steps=...)
def test_synthetic_history_pairs_every_tool_call_with_exactly_one_result(steps): ...
    # ids unique, each assistant call followed by one tool message with the same id
```

- [ ] **Step 2:** Run. Expected: FAIL only where behavior is missing; investigate any other failure as a bug in milestone 1 code and fix it with its own failing test first.
- [ ] **Step 3:** Fix what the tests expose; do not weaken the assertions.
- [ ] **Step 4:** Checks pass.
- [ ] **Step 5:** Commit `test: add chaos and history-schema tests`; push.

### Task 9: Demo statistics and docs

**Files:** Modify: `src/agent_jit/demo.py`, `README.md`; Test: `tests/unit/test_demo.py`

- [ ] **Step 1: Write the failing test**

```python
async def test_demo_report_carries_stats(tmp_path):
    r = await run_demo(tmp_path)
    assert (r.stats.plain, r.stats.compiled, r.stats.fallback) == (2, 1, 2)
    assert r.stats.compile_tokens == 0
```

- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Add `DemoReport.stats: RunStats | None = None` filled from `Wrapped.stats` and print one summary line. README: status "milestone 2", describe invalidation, breaker, ROI gate and branches, state that `DEFAULT_ROUTER_TOKENS` is a default and not a measurement, update Limits (no manual re-enable of a tripped skill; branches need a categorical discriminator; no loops). No numbers except those a script printed.
- [ ] **Step 4:** Run the three checks and `python -m agent_jit.demo`. Expected: PASS; the five run lines are unchanged.
- [ ] **Step 5:** Commit `feat: report stats in the demo and update docs`; push; check CI is green.
