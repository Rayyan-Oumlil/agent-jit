# agent-jit

**A JIT compiler for LLM agents.** agent-jit watches a tool-using agent work, spots the multi-step
tasks it repeats, and compiles them into guarded Python code that runs without the LLM. When
something unexpected happens mid-run, it hands control back to the LLM without repeating any action
already taken.

> Status: planning. Nothing is built or measured yet. See [docs/PLAN.md](docs/PLAN.md).

## How it works (planned)

1. **Record** every agent run as a trace.
2. **Detect** recurring tool-call patterns.
3. **Compile** them into Python with guards (type, format, non-empty, allowed-value checks).
4. **Run** the compiled path with no inner-loop LLM calls.
5. **Fall back** to the LLM on a guard failure, replaying completed steps as tool history.

Inspired by tracing JIT compilers (PyPy, LuaJIT) and building on TraceCompiler
(arXiv 2608.02680), which compiles agent traces offline but has no runtime.

## License

Apache-2.0 (planned).
