# agent-jit v1 design

Design decisions for v1. It adds to `docs/PLAN.md` (design, prior work, evaluation) and settles what
the plan leaves open. Where they disagree, this document wins.

## Intent

Success: a complete, tested v1 with a demo, a safety story
that holds up under review, and measured results, whatever they turn out to be.

- **Goals:** a package, a recorder, an analysis and compiler pipeline, a runtime with fallback and a
  journal, a router, an evaluation harness (including AppWorld), and property and chaos tests.
- **Non-goals:** a new agent framework; finding paying users; compiled irreversible actions.
- **Anti-goals:** a claim without a script behind it; a safety guarantee stronger than the code gives.

## Approaches considered

| Approach | Trade-off | Decision |
|---|---|---|
| A. Full plan | Most credible, highest risk of not finishing | **Chosen** |
| B. Focused core, own benchmark | About 3 weeks, less convincing benchmark | Rejected (was the recommendation) |
| C. Extend an existing gateway project instead | No standalone library | Rejected |

## Decisions

These fill gaps in the plan.

### Agent contract
- The API is async. The wrapped agent is `async agent(request, llm, tools, history) -> str`.
  It must accept prior `history`, otherwise fallback is impossible. Agents that cannot are
  not supported in v1.
- Tools are registered with a name, a JSON schema and an effect: `read`, `write`,
  `irreversible`. Unannotated means `write`.
- Only successful runs are compiled. `wrap(..., success_check=fn)` decides success. Without a
  check, runs are recorded but never compiled.

### Grouping and routing
- Traces are grouped by their sliced tool-name sequence.
- An argument value found in the request becomes a skill parameter. A value found in an earlier
  tool output becomes a data dependency. A value equal in every trace is a constant. Any other
  argument of a mutating call blocks compilation.
- The router is one LLM call that returns a skill plus parameters, or "none". Parameters are
  validated before any tool runs; invalid means run the plain agent.

### The final answer
- Compiled code answers from a template whose variable parts are all traceable to the request
  or tool outputs.
- If the recorded answers cannot be templated that way, the skill makes one LLM call to phrase
  the answer. It gets no tools, and its tokens are counted. Such runs are reported separately
  from zero-inner-call runs.

### No double execution
- Before a mutating call, a journal row (run id, tool, canonical arguments) is committed to
  SQLite, then marked `done`, `failed` (the tool raises `ToolRejected`, meaning nothing happened) or `unknown`.
- Within one run, a repeat of a `done` call made during fallback returns the stored result and
  does not execute. Separate runs are not deduplicated.
- A timeout or unclassified error is `unknown`. It is never retried unless the tool accepts an
  idempotency key. Otherwise the run stops and reports that a human must check.
- **Stated guarantee:** the runtime does not knowingly repeat a mutating call within a run. It
  is not exactly-once, and the README says so.
- A fallback LLM that repeats a call with *different* arguments is not caught. Documented limit.
- Resuming a run after a process crash is out of scope; its pending rows read as `unknown`.

### Guards
- After a failed guard, compiled code runs no further tool. The fallback agent may then do the
  remaining steps.
- Traces only show successful cases, so a missing guard can fire a wrong action while an extra
  guard only causes a fallback. Therefore: a boolean or short categorical string that was
  constant across traces, in a read result preceding a write, becomes an equality guard.
- Values that vary get type, non-null, non-empty, numeric-sign and fixed-format checks
  (uuid, email, ISO date, digits).
- `min_support=2` stays the default for the demo. The evaluation also reports 3 and 5.
- Known limit: a condition the traces never read cannot be guarded.

### Branches and transforms
- Two sequences with a shared prefix branch only if a guardable value separates them. Otherwise
  they stay separate skills and ambiguous ones are not compiled.
- Loops over lists are not compiled in v1.
- Transforms: int/str conversion, trimming, case change, fixed prefix removal, ISO date slicing.

### Generated code
- Trace and tool data are emitted only with `repr()`; names are validated identifiers. Tool
  output must never become executable code. Tests include hostile strings.
- Skills are written as `.py` files with a hash of each tool schema. A schema change disables
  the skill.

### Costs
- The compiler itself calls no LLM, so compilation costs no tokens unless that changes. The
  recurring cost is the router, paid on hits **and** misses; both are counted.
- ROI gate: compile when mean inner-loop tokens of the grouped traces exceed the estimated
  router tokens.
- Circuit breaker: disable a skill when more than half of its last 10 runs fell back
  (minimum 5 runs). Configurable.

### Evaluation
- As `PLAN.md` section 6. Cache baselines replay against sandboxed tools only.
- Week 1 also reads ReTrace, AgentPRO (arXiv 2611.00628) and arXiv 2611.10022. A search on
  2026-11-28 surfaced them; they are not in `PLAN.md` and have not been read. ReTrace sounds
  close to this project.
- Traces can hold private data: the SQLite file and generated skills are git-ignored by default.

## Constraints

- Python 3.11+, ruff, mypy --strict, pytest and Hypothesis, CI on 3.11 and 3.12, Apache-2.0.
- API spend is budgeted per run (model, call count, estimated cost) before it happens.

## Order of work

The five weeks of `PLAN.md` section 7. Weeks are working weeks, not calendar weeks: exam weeks
do not count. The first demonstrable milestone is the end of week 2.

## Left to the builder

Module internals, SQLite schema, mock LLM design, the toy agent's five tools, chart styling.
