# Week-1 AppWorld checks (2026-11-28)

Read from public pages only; nothing installed, no API spend. Source: the AppWorld README, paper
(arXiv 2407.18901), the "Developing New Task Generators" guide and the leaderboard JSON, all read on
2026-11-28. Items marked *unverified* were not stated verbatim on a page read.

## Check 2: can AppWorld's APIs be discrete tools? Yes, there is a native route
- Agents normally call `apis.{app}.{api}(**params)` in Python. The README also documents a REST form
  and "first-class" MCP support (`appworld serve mcp`, `world.mcp.list_tools()`,
  `world.mcp.call_tool(...)`), plus OpenAI function-calling API docs
  (`data/api_docs/function_calling/`, `api_docs.function_calling()`).
- Each API documents parameters, type constraints and an output JSON schema; responses are dicts.
- So an adapter can expose APIs as discrete tools without CodeAct. Still to confirm by running it:
  that effects (read/write) can be annotated per API, and that a tool-calling agent can finish tasks.

## Check 3: more task variants with working evaluation? Partly
- Each scenario has a task generator (setup, solution, evaluation programs) that makes variations.
- Generators and solutions are public for `train` and `dev` only. For `test_normal` and
  `test_challenge` only the evaluation programs are released.
- A guide documents authoring new task generators, with state-based `test.case(...)` evaluation.
- Implication: generated variants for the payback curve are plausible from train/dev generators,
  but the credibility run on Test-Normal uses the fixed tasks (3 per scenario).
- *Unverified:* Test-Normal has 56 scenarios (inferred from leaderboard score granularity);
  data download size is not stated; Python 3.11+, Apache-2.0 for public code (protected bundles use
  a different license and must not be posted online).

## Check 1: model selection (needs your approval, not run)
The leaderboard shows strong open and closed models far above the paper's GPT-4o ReAct baseline of
48.8% (top self-reported entries are above 90%; unverified submissions). Task success should not be
the bottleneck for a recent model. Running 10 tasks with 2-3 candidate models costs API money:
proposal pending, with model names, call counts and a cost estimate, before anything is run.

## Run results (2026-11-29, local install, no API spend)
Installed `appworld` 0.1.3.post1 (PyPI) in a venv outside the repo, Python 3.11.9, Windows 11.
`appworld install` and `appworld download data` succeeded; data is 178 MB.

| Finding | Evidence |
|---|---|
| Correction to check 2: the PyPI release has no `world.mcp` | `AppWorld` object has no `mcp` attribute; no "mcp" in the package source. The README's MCP support is not in 0.1.3.post1. |
| Function-calling docs do exist | `data/api_docs/function_calling/*.json`: 457 tools over 11 apps (spotify 91, amazon 66, splitwise 65, todoist 56, venmo 54, gmail 42, phone 30, file_system 26, simple_note 17, supervisor 6, api_docs 4). |
| The full tool list is too big for a small local model | 290,477 characters of schema in total; spotify alone is 54,874 characters. Local models were screened at `num_ctx` 4096. |
| Each task allows all 11 apps | Train task `82e2fac_1` lists all 11 in `allowed_apps`, so app filtering needs a router step. |
| Windows needs `timeout_seconds=None` | `AppWorld.execute` calls `signal.SIGALRM`, which Windows lacks. Passing `timeout_seconds=None` works. |
| Splits | train 90 tasks, dev 57 tasks. |

Not run: any model on any task. Check 1 (10 tasks, 2-3 models) is still open; with local models it costs no API money, but
the tool-list size above means the adapter needs app filtering or a code-writing agent first.
