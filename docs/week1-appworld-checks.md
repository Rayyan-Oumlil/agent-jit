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

## Check 1: model selection (needs API spend; not run at this point)
The leaderboard shows strong open and closed models far above the paper's GPT-4o ReAct baseline of
48.8% (top self-reported entries are above 90%; unverified submissions). Task success should not be
the bottleneck for a recent model. Running 10 tasks with 2-3 candidate models costs API money:
proposal pending, with model names, call counts and a cost estimate, before anything is run.

## Run results (2026-11-29, local install, no API spend)
Installed `appworld` 0.1.3.post1 (PyPI) in a venv outside the repo, Python 3.11.9, Windows 11.
`appworld install` and `appworld download data` succeeded. Numbers below come from
`benchmarks/appworld_facts.py` (raw: `benchmarks/results/appworld_facts.json`); the data folder is 169,575,739 bytes.

| Finding | Evidence |
|---|---|
| Correction to check 2: the PyPI release has no `world.mcp` | `AppWorld` object has no `mcp` attribute; no "mcp" in the package source. The README's MCP support is not in 0.1.3.post1. |
| Function-calling docs do exist | `data/api_docs/function_calling/*.json`: 457 tools over 11 apps (spotify 91, amazon 66, splitwise 65, todoist 56, venmo 54, gmail 42, phone 30, file_system 26, simple_note 17, supervisor 6, api_docs 4). |
| The full tool list is too big for a small local model | 256,659 characters of compact schema JSON in total (canary strings removed); spotify alone is 48,140. Local models were screened at `num_ctx` 4096. |
| Each task allows all 11 apps | Train task `82e2fac_1` lists all 11 in `allowed_apps`, so app filtering needs a router step. |
| Windows needs `timeout_seconds=None` | `AppWorld.execute` calls `signal.SIGALRM`, which Windows lacks. Passing `timeout_seconds=None` works. |
| Splits | train 90 tasks, dev 57 tasks. |


## Check 1 result: three local models, 10 train tasks each (2026-11-29, no API spend)
Command (inside the AppWorld venv, `APPWORLD_ROOT` and `PYTHONUTF8=1` set):
`python benchmarks/appworld_check1.py --models nemotron-3-nano:4b gemma4:e4b qwen3.5:9b`.
Raw results: `benchmarks/results/appworld_check1.json`. Setup: every ninth train task, discrete function-calling tools
(supervisor + api_docs + apps named in the instruction, chosen by a keyword router), `num_ctx` 16384, at most 12 turns,
768 new tokens per turn, up to 3 nudges when a model stops without finishing, AppWorld's own evaluator for scoring.

| Model | Tasks passed | Called complete_task | Tool errors | Nudges used | Max prompt tokens | Wall time |
|---|---|---|---|---|---|---|
| nemotron-3-nano:4b | 0/10 | 2 | 22 | 24 | 12,953 | 336 s |
| gemma4:e4b | 0/10 | 8 | 6 | 11 | 16,204 | 264 s |
| qwen3.5:9b | 0/10 | 3 | 4 | 9 | 16,360 | 706 s |

What the runs show (read from transcripts and the JSON, not inferred):
- The scorer works: `benchmarks/appworld_facts.py` submits nothing (`success=False`) and then the known answer for task `82e2fac_1` (`success=True`) through the same code path.
- gemma4:e4b follows the login steps and finishes 8 of 10 tasks, but gives up with a "could not find it" answer after
  picking the wrong tools (for example `show_liked_playlists` instead of listing the playlist library).
- nemotron-3-nano:4b skips the login, calls APIs with invented ids and an empty or made-up token, and after a nudge
  writes tool calls as plain text that Ollama does not parse.
- Prompts reach 16.2k-16.4k tokens for gemma and qwen, so the 16384 context is nearly full: long tool lists plus
  tool output leave little room. One qwen task (127 tools) was refused outright for exceeding the context.
- Conclusion for the plan: with this setup these three local models cannot be the AppWorld agent. This is a small
  sample (10 tasks per model, one attempt, temperature 0), so it rules out "easy with local models", not every
  local model or prompt.

Implication: the AppWorld credibility run needs a stronger model. That means API spend, which needs a budget with
model, call count and cost estimate first (see the design notes); nothing has been spent.

## Haiku smoke test (2026-11-29, paid, capped)
Command (AppWorld venv; the key comes from `ANTHROPIC_API_KEY`, never the command line):
`python benchmarks/appworld_eval.py --llm haiku --tasks 5 --systems plain --budget-tokens 600000`.
Raw results: `benchmarks/results/appworld_haiku_smoke.json`. Model `claude-haiku-5-5`, plain agent only, first five
train tasks of the stride-9 sample, same tools and prompt as the local-model check.

| Item | Result |
|---|---|
| Episodes finished | 3 of 5 tasks; the 4th was cut off by the token cap, the 5th never started |
| Passed (AppWorld evaluator) | 2 of the 3 finished tasks |
| API calls | 26 |
| Tokens | 588,685 total: input 126,403, output 12,820, cache write 51,504, cache read 397,958 |
| Estimated cost | about $0.029 at list prices (an estimate, see `PRICE_PER_MTOK` in the script) |

Reading it: the same harness that gave 0 of 30 with three local models gave 2 of 3 with Haiku, so AppWorld is viable
with a hosted model. Three finished tasks cannot estimate a success rate. The token cap counts cache reads like fresh
tokens although they cost a tenth as much, so it stopped the run at about $0.03; a dollar cap would be a better guard.
One task used 292,837 tokens by itself, so cost per task varies a lot.
