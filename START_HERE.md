# START HERE: instructions for the Claude session building agent-jit

You are building **agent-jit**, a complete, working, tested project, in this repository.

Read, in order: `CLAUDE.md` (rules), `docs/PLAN.md` (design, prior work, evaluation, schedule).

## Goal: a complete v1, not a prototype

"Complete" means all of this works and is tested:

1. **Package scaffold**: `pyproject.toml` (Python 3.11+, src layout, package `agent_jit`), ruff,
   mypy --strict, pytest + Hypothesis, Apache-2.0 LICENSE, `.gitignore`, and a GitHub Actions
   workflow running all three on 3.11 and 3.12.
2. **Recorder**: `tracer.py` wraps an LLM client and a tool registry and records every run to
   SQLite (`ir.py` holds Trace, TraceStep, ProvenanceEdge and the IR node types).
3. **Analysis**: `provenance.py` (value attribution across steps, nested JSON, a few deterministic
   transforms), `slicer.py` (backward slicing from mutating calls and the final answer),
   `guards.py` (Daikon-style guard synthesis over N traces), multi-trace alignment into branches.
4. **Compiler**: IR -> readable Python source, with the refusal rules in PLAN section 3
   (ungrounded mutating arguments, too few traces, irreversible tools by default).
5. **Runtime**: router (one cheap LLM call for intent + parameters), compiled execution,
   GuardViolation -> synthetic tool-history fallback, a dedupe layer at the tool boundary so a
   mutating call never runs twice, stats + circuit breaker, schema-hash invalidation, and an ROI
   gate (compile only when expected savings exceed compile cost).
6. **Toy agent demo** with 5 mocked tools (some read, some write) that shows: run 1 and 2 recorded,
   compile, run 3 with zero inner LLM calls, a guard failure that falls back cleanly with no
   double side effect. Runnable with one command and **no API key** (mock LLM).
7. **Evaluation harness** in `benchmarks/` for the two-part plan (PLAN section 6), with baselines
   (plain agent, exact cache, semantic cache, LOOP-style one-shot replay) and every metric
   including compile tokens, plus the cumulative-net-tokens chart.
8. **Docs**: README with quickstart, architecture diagram, the generated-code example, safety
   guarantees, and a results section that stays empty until real numbers exist.

## Checkpoints where you must stop and ask Rayyan

- **Before spending any API money** (real LLM calls for the evaluation): say which model, how many
  calls, and an estimated cost; wait for a yes. Everything else must work with mock LLMs first.
- **After the week-1 checks** (PLAN section 6: AppWorld function-calling mode, task variants,
  model choice): report what you found and the evaluation you propose before building the adapter.
  If AppWorld is a poor fit, propose the text-to-SQL repetitive workload instead.

## Working rules

- Build in the order of PLAN section 7. The toy end-to-end demo (step 6) must work before the
  evaluation harness.
- Every module lands with unit tests; property tests (Hypothesis) guard the runtime invariants;
  chaos tests cover schema drift, empty results, tool errors.
- Never write a number that was not measured by a committed script. README results stay empty
  until then.
- Commit after each working piece and push.
- Finish with a summary: what works, test count and status, what the week-1 checks found, what
  needs API money to measure, and what is left.
