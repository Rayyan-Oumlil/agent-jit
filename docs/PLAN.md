# agent-jit: project plan

Written 2026-11-28 from a research session (papers read in full where marked). Every number in
this file is a **target**, not a result. Nothing here has been built or measured yet.

## 1. What it is

An open-source Python library that wraps an existing tool-using LLM agent and makes it faster and
cheaper on work it repeats, the way a tracing JIT (PyPy, LuaJIT) speeds up hot code:

1. **Record**: every run is logged as a trace (user request, LLM decisions, tool calls, arguments,
   results).
2. **Detect**: when the same kind of request keeps producing the same tool-call pattern, the
   pattern is "hot".
3. **Compile**: the hot pattern becomes plain Python code with **guards** (checks that the
   situation really matches: types, non-empty results, formats, allowed values).
4. **Fast path**: next time, the compiled code runs with zero inner-loop LLM calls (one cheap LLM
   call for routing and parameter extraction in v1).
5. **Fallback (deoptimization)**: if a guard fails at step k, steps 0..k-1 are replayed to the LLM
   as already-executed tool history, so nothing runs twice, and the LLM finishes the task. The new
   run is recorded and can refine the compiled path.

## 2. Prior work (verified 2026-11-28) and where this project fits

Do not claim any of these is missing or identical.

| Work | What it does | Gap agent-jit fills |
|---|---|---|
| **TraceCompiler** (arXiv 2608.02680, read in full) | Mines clusters of agent traces offline, compiles "mostly deterministic" typed workflows with an argument-level provenance rule | Authors: *"executing a compiled workflow requires a runtime for its Workflow IR, and we have none"*; *"we claim no net efficiency result"*; only 2 of 56 AppWorld scenarios compiled. **agent-jit is the runtime + online loop + net-cost measurement.** Build on their dependency rule and cite them. |
| **LOOP Skill Engine** (arXiv 2605.14237, read) | One-shot recording, branch-free replay, periodic tasks only, inside its own framework (buddyMe) | Multi-trace compilation with branches; framework-agnostic |
| **AgentRR** (arXiv 2505.17716, read) | Mostly a vision paper: record, summarize to "experience", replay with check functions | A working implementation with measurements |
| **SpeedRunner** (arXiv 2608.11338) | "Programmatic skill learning best reduces agent cost": ~1/8 of ReAct cost on BabyAI | LLM still orchestrates skills at every step; targets game-like environments. agent-jit removes the LLM from the loop on a hit, with guards + mid-run fallback, for tool/API agents. **Closest competitor: cite it, ideally use it as a baseline.** |
| **ASI** (CMU, COLM 2025), **SkillWeaver**, **AWM** | Turn trajectories into reusable functions or prompt text | An LLM still decides when to call them; AWM adds prompt text, not code |
| **Speculative tool execution** (PASTE, Speculative Actions ICLR 2026, SPORK) | Predict and pre-run the next tool call | Related, not the same; possible stretch goal |

Honest positioning: the *concept* (trajectories into reusable code) exists. What is new is the
complete online tracing-JIT runtime for tool agents: ROI-gated compilation, runtime guards,
mid-run deoptimization without double side effects, and net savings that include compile cost.

## 3. Design decisions already made

- **Routing (v1):** one cheap LLM call classifies the request and extracts parameters, then the
  compiled path runs. Pure regex/NER routing was judged too brittle.
- **Fallback:** synthetic tool-history continuation, never re-execution of completed steps.
- **Real no-double-execution guarantee:** synthetic history stops the *runtime* from re-running a
  step, but the resuming LLM could still call the tool again. Add a dedupe layer at the tool
  boundary (idempotency keys on mutating calls).
- **Compile only when it pays:** estimated future savings > compile cost; demote skills whose
  guard-failure rate is high over a sliding window (circuit breaker).
- **Tool effects:** every tool is `read`, `write` or `irreversible`; unannotated tools default to
  `write`. Never compile a mutating step whose arguments lack provenance (not traceable to the user
  request or an earlier tool output). No compiled irreversible steps by default.
- **Compile to Python source** (inspectable in git, real stack traces), not a JSON interpreter.

## 4. The computer science underneath (learn these; interviews go here)

- **Tracing JITs** (PyPy, LuaJIT, TraceMonkey): hot-path detection, traces, guards, side exits,
  deoptimization, trace trees (a frequent side exit gets its own compiled branch).
  Where the analogy breaks: side effects are external and irreversible; compilation is slow and
  costs tokens; input equivalence is semantic, not an instruction pointer.
- **Invariant inference** (Daikon): guards = invariants that hold over all positive traces, from a
  small template set (non-null, non-empty, enum membership, numeric sign, regex format).
- **Dataflow / provenance**: def-use edges from values in tool outputs to arguments of later calls;
  **backward slicing** from mutating calls and the final answer deletes dead exploration.
- **Process mining / alignment**: merge several traces of one intent into branches.

## 5. Architecture (v1)

```
agent_jit/
  ir.py          # Trace, TraceStep, ProvenanceEdge, IR nodes (Guard, ToolCall, Branch, Return)
  tracer.py      # wraps the LLM client and tool registry; records traces (SQLite)
  provenance.py  # value attribution across steps (JSONPath, simple transforms)
  slicer.py      # backward dead-code slicing
  guards.py      # Daikon-style guard synthesis over N traces
  compiler.py    # IR -> Python source; refusal rules
  router.py      # one cheap LLM call: intent + parameters
  runtime.py     # executes compiled skills; GuardViolation -> synthetic-history fallback
  stats.py       # hits, fallbacks, tokens saved, compile tokens, circuit breaker
  adapters/      # anthropic, openai, mcp, appworld
benchmarks/
tests/{unit,property,chaos}/
docs/
```

Target public API:

```python
from agent_jit import AgentJIT

jit = AgentJIT(db_path="jit.sqlite", min_support=2)
agent = jit.wrap(my_agent)
result = await agent.run("Refund order 8821 for the damaged item")
```

## 6. Evaluation (this decides whether the project is credible)

**Week-1 checks before committing to a benchmark:**
1. **Model selection.** AppWorld is hard: GPT-4o reached 48.8% task completion on Test-Normal (HAL
   leaderboard). The JIT compiles only successful runs, so a weak model leaves little to compile.
   Run 10 tasks with 2-3 candidate models first; pick by success rate and cost.
2. **AppWorld's action space.** AppWorld agents usually write Python code (CodeAct style). Confirm
   the APIs can be exposed as discrete function-calling tools before building the adapter.
3. **Task variants.** AppWorld has 750 tasks from 250 scenarios, only **3 tasks per scenario**.
   Check whether its task generator can produce more variants *with working evaluation tests*.

**Two-part evaluation:**
- **(a) Credibility:** AppWorld Test-Normal (56 scenarios), compile after 2 runs, test on the 3rd.
- **(b) Payback curve on a repetitive workload:** generated AppWorld variants if (3) works,
  otherwise a text-to-SQL analyst agent answering ~20-50 recurring question types over a sample
  database (the ideal JIT workload).

**Baselines:** plain agent; exact-match cache; semantic cache; LOOP-style one-shot replay;
SpeedRunner if feasible.

**Metrics (all reported, nothing hidden):** net tokens per task **including compile tokens**,
latency p50/p95, task success, hit rate, guard-fallback rate, compile/refuse rate.

**The one chart:** cumulative net tokens vs. episode number, showing the point where compile cost
pays back (or honestly showing that it doesn't).

## 7. Five-week plan

| Week | Deliverable |
|---|---|
| 1 | Week-1 checks above. Trace recorder (SQLite), provenance engine, slicer, a toy 5-tool agent |
| 2 | **End-to-end demo on the toy agent:** compile after run 2, zero inner LLM calls on run 3, clean fallback on a guard failure |
| 3 | Multi-trace alignment, branches, guard synthesis, refusal rules, schema-hash invalidation, tool-boundary dedupe |
| 4 | AppWorld adapter (or text-to-SQL workload), baselines, full evaluation, chaos tests |
| 5 | Ablations, plots, README with the payback chart, PyPI package, blog post |

Cut first if behind: loops over lists (keep bounded sequences + branches), the secondary
benchmark, SpeedRunner baseline.

## 8. Testing

- Unit (pytest): provenance on nested JSON, slicing, guard synthesis, codegen validity.
- Property-based (Hypothesis): compiled code never fires a mutating tool after a failed guard;
  fallback histories always match the provider's tool-message schema.
- Chaos: dropped keys, changed types, empty lists, HTTP 429/500, schema changes mid-run; assert
  zero double-executed mutating calls.
- CI: ruff, mypy --strict, pytest on Python 3.11/3.12.

## 9. Risks

1. Savings turn out small (router call eats the margin on short tasks). Report the break-even task
   length honestly; that is still a result.
2. Few compilable scenarios (weak model, string/date transforms provenance can't see). Support a
   small library of deterministic transforms; report coverage vs. precision.
3. The field moves fast (new papers monthly). Re-check prior work before launch; cite everything.
4. Scope creep into a full agent framework. Keep it a middleware library (< ~4,000 lines).

## 10. Career framing (only after real numbers exist)

CV bullet template (fill [X] only with measured values):
"Built agent-jit, an open-source tracing-JIT runtime for LLM agents that compiles recurring
tool-call traces into guarded Python with mid-run LLM fallback, cutting net tokens by [X]% and
median latency by [Y]x on [benchmark], compile cost included."

Honest note from the research session: this project is worth building if the benchmark result is
strong; a modest result makes it "another AI project". OpenProxyAI remains the stronger CV item.
A later stretch goal is integrating agent-jit into OpenProxyAI as a gateway feature.
