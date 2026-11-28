# agent-jit

A tracing-JIT runtime for tool-using LLM agents. Read `docs/PLAN.md` before any task: it holds the
design decisions, the verified prior work and the evaluation plan.

## Rules

1. **Never invent results.** Every number in docs, README, commits or a CV bullet is either
   measured by a script in `benchmarks/` (with the command to reproduce it) or labeled as a target.
2. **Net cost includes compile cost.** Never report savings without the tokens the compiler spent.
3. **Prior work is cited, never claimed missing.** Before writing "nothing does X", re-check
   `docs/PLAN.md` section 2 and search again; the field publishes monthly.
4. **Safety first in the runtime.** A mutating tool never runs after a failed guard; completed
   steps are never re-executed on fallback; unannotated tools are treated as `write`.
5. **Small, tested steps.** Every module lands with unit tests; property-based tests guard the
   runtime invariants. CI must stay green (ruff, mypy --strict, pytest).
6. **Keep it a library.** Middleware that wraps existing agents, not a new agent framework.
7. Commit and push at the end of every working session; uncommitted work is lost.
