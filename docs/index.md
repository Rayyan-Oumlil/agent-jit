---
layout: default
title: agent-jit
---

# agent-jit

A tracing-JIT runtime for tool-using LLM agents: it compiles repeated tool-call traces into guarded
Python and hands the job back to the agent, with already-executed tool history, when a guard fails.

- [I tried to compile an LLM agent into code. Here is what worked and what didn't.](blog-post)
- [Source and README](https://github.com/Rayyan-Oumlil/agent-jit)
- [PyPI: agent-jit-runtime](https://pypi.org/project/agent-jit-runtime/)

Measured results and their reproduction commands are in the repository's
[README](https://github.com/Rayyan-Oumlil/agent-jit#evaluation-milestone-3).
