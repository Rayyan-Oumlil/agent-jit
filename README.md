# agent-jit

**A JIT compiler for LLM agents.** agent-jit watches a tool-using agent work, spots the multi-step
tasks it repeats, and compiles them into guarded Python code that runs without the inner-loop LLM.
When a guard fails mid-run, it hands the job back to the agent as already-executed tool history, and
a journal at the tool boundary stops a write from running twice.

> **Status: milestone 1 of 3.** An end-to-end toy demo works with a mock LLM and no API key.
> Nothing has been measured against a real model yet, so there are no results in this README.
> Design: [docs/PLAN.md](docs/PLAN.md) and
> [docs/superpowers/specs/2026-11-28-agent-jit-design.md](docs/superpowers/specs/2026-11-28-agent-jit-design.md).

## Try it (no API key)

```bash
pip install -e ".[dev]"
python -m agent_jit.demo
```

The demo runs a toy refund agent five times against a mock LLM (a deterministic script):

| Run | What happens |
|---|---|
| 1, 2 | The agent runs normally and is recorded. After run 2 the repeated pattern is compiled. |
| 3 | A router (one LLM call) picks the compiled skill; zero inner-loop LLM calls. |
| 4 | A guard fails *after* the refund ran. The agent resumes, asks to refund again, and the journal answers without executing. |
| 5 | A guard fails before any write. The agent finishes without refunding. |

The token counts it prints come from the mock script; they are not measurements.

## How it works

```
request ──> router (1 LLM call) ──hit──> compiled skill ──guards ok──> answer
               │                              │
               │ miss                         └─guard fails─> agent continues from synthetic
               v                                              tool history (journal blocks repeats)
          plain agent ──> RecordingTools(JournaledTools(tools)) ──> traces (SQLite)
                                                                       │
                          bind arguments, slice dead reads, synthesize guards, emit Python
```

1. **Record**: every run is stored as a trace (`tracer.py`, `store.py`).
2. **Bind**: each tool argument is traced to the request (a parameter), an earlier tool output (a
   data dependency) or a constant seen in at least two traces (`provenance.py`). An argument that
   cannot be traced makes compilation refuse.
3. **Slice**: failed reads and reads nothing depends on after the last write are dropped; a
   successful read before a write is always kept (`slicer.py`).
4. **Guard**: invariants that held in every successful trace become checks (`guards.py`).
5. **Compile**: readable Python source, validated against a whitelist before it ever runs
   (`compiler.py`).
6. **Run and fall back**: `runtime.py`, `router.py`, `core.py`.

A generated skill (from the demo):

```python
async def run(ctx, *, order_id):
    s0 = await ctx.call(0, 'get_order', {'order_id': order_id}, GUARDS)
    s1 = await ctx.call(1, 'get_customer', {'customer_id': ctx.get(s0, ('customer_id',), 'identity')}, GUARDS)
    s2 = await ctx.call(2, 'refund_order', {'order_id': order_id, 'amount': ctx.get(s0, ('amount',), 'identity')}, GUARDS)
    ...
```

## Safety guarantees (and what they are not)

- Compiled code runs no further tool after a failed guard. What happens next is up to the agent
  that takes over (in the demo's run 4 it asks to refund again, and the journal blocks the repeat).
  Unannotated tools are treated as `write`; `irreversible` tools are never compiled.
- **The runtime does not knowingly repeat a mutating call within a run.** Each mutating call is
  journaled before it runs. If its outcome is unknown (timeout, cancellation, unclassified error),
  the run performs no further write and says a human must check.
- Tool output and trace data reach generated source only through `repr()` of validated literals, and
  skills are re-checked against an AST whitelist at load time.
- The router can only choose a skill and copy values that literally appear in the request.

**This is not exactly-once.** See the limits below.

## Limits

- Not exactly-once: a crash can leave a call `unknown`, and resuming after a process crash is not
  supported.
- A fallback agent that repeats a write with *different* arguments is not caught.
- A condition the traces never read cannot be guarded. Numbers are guarded only by type and sign,
  so a threshold such as "under 30 days" read from a tool is not checked.
- With few traces a value can coincide by chance. Writes refuse the cases it can detect (a request
  value that also appears in an earlier output, two output fields with the same value, a numeric
  constant), but a coincidence across only two traces can still bind to the wrong source.
- Ids written like `ORD-9001` or `1,234` are not matched in requests, so those requests go to the
  plain agent.
- No branches yet: sequences that diverge become separate skills, and ambiguous ones are not
  compiled. Loops over lists are not compiled. Arguments taken from list items past the first are
  not bound.
- Retried runs (a failed step followed by a retry) are not compiled.
- A request value that also appears in an earlier tool output is refused for writes (the source is
  ambiguous), except when the output merely echoes the request value.
- Bookkeeping that fails after a run's tools already ran (an unsavable trace, a compile error) is
  reported in `Wrapped.problems` / `Wrapped.refusals`, never raised.
- Skills live as long as the `Wrapped` object; one database file is assumed to serve one agent.
- No schema-hash invalidation, ROI gate or circuit breaker yet (milestone 2).

## Results

None yet. Numbers will appear here only when a script in `benchmarks/` produced them, together with
the command to reproduce them and the tokens the compiler spent.

## Development

```bash
pip install -e ".[dev]"
ruff check . && mypy --strict src tests && pytest
```

## Prior work

Closest published work, to be read and cited, not claimed missing: TraceCompiler (arXiv 2608.02680),
which compiles agent traces offline and states it has no runtime; ReTrace (2611.14492), AgentPRO
(2611.00628) and SkillCache (2611.10022). See [docs/prior-work-notes.md](docs/prior-work-notes.md).

## License

Apache-2.0.
