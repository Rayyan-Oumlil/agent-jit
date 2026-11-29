# Support-desk workload results

AppWorld gave no savings result (see [appworld-results.md](appworld-results.md)), so this workload
repeats the *same* request shapes with different ids. Every number below is read from a JSON in
`benchmarks/results/`; reproduce with `benchmarks/support_desk_eval.py`.

Setup: 36 requests (6 types x 6, seed 11), a fresh sqlite desk per episode, success = database state
or answer text (an oracle, also used by agent-jit as its recording signal). Types: refund, status,
cancel, notify, email, count. The count answer is computed by the model, so it cannot be traced.
Cache baselines use a loose lexical similarity (0.5). agent-jit compile cost is 0 tokens because the
compiler is deterministic Python (no LLM call); net tokens are therefore the agent's own tokens.

## Results

| Run | System | Success | Hit rate | Net tokens |
|---|---|---|---|---|
| Scripted mock policy (upper bound, not a model) | plain | 36/36 | 0% | 5,760 |
| | jit | 36/36 | 33% | 4,800 (-17%) |
| | semantic / loop cache | 8/36 | 83% | 960 (wrong answers) |
| gemma4:e4b, before the request-shape gate | plain | 32/36 | 0% | 39,534 |
| | jit | 30/36 | 28% | 31,490 (-20%) |
| gemma4:e4b, final code (d695100) | plain | 32/36 | 0% | 39,534 |
| | exact cache | 32/36 | 0% | 39,534 |
| | semantic / loop cache | 8/36 | 83% | 6,875 (wrong answers) |
| | jit | 34/36 | 42% | 30,111 (-24%) |

Files: `support_desk_mock.json`, `support_desk_gemma4.json`, `support_desk_gemma4_gated.json`.
Local-model tokens are the server's counts; Ollama's `prompt_eval_count` excludes a cached prefix,
so absolute token figures for the local model are approximate. One seed, one model, one run each.

## Haiku 5.5, three seeds

Same workload, plain agent vs agent-jit, `--llm haiku --budget-usd 0.15` per system, seeds 11, 12, 13
(different request sets and order). Files: `support_desk_haiku_seed{11,12,13}.json`.

| Seed | plain success / tokens | jit success / tokens | jit hit rate | Token change |
|---|---|---|---|---|
| 11 | 36/36, 99,231 | 36/36, 84,952 | 22% | -14.4% |
| 12 | 36/36, 99,168 | 36/36, 79,499 | 28% | -19.8% |
| 13 | 36/36, 99,357 | 36/36, 67,038 | 53% | -32.5% |
| mean | 108/108, 99,252 | 108/108, 77,163 | 34% | -22.3% |

Estimated API spend for all six runs: $0.036 (list-price estimate from token usage, not billed).
Compile cost is 0 tokens (deterministic compiler). Success is identical, 108/108 for both, so on this
model there is no quality difference to report, only the token difference. Savings vary a lot by
seed (14% to 33%) because the hit rate depends on how many repeats of each request type a seed
produces before the skill is compiled; three seeds are enough to show the spread, not to put a
confidence interval on the mean.

## What the numbers say

- **Cheap caches are fast and wrong.** The semantic and loop-replay baselines hit on 83% of
  requests and succeed on 22%: "Refund order 7867" is close to "Refund order 2688" lexically, and the
  cached answer or replayed call acts on the old id. This is the failure mode agent-jit targets.
- **agent-jit saved 24% of tokens on the real local model at equal or better success** (34/36 vs
  32/36 for the plain agent), with the caveat that a single run on one seed cannot separate the
  success difference from noise.
- **count never compiles** (model-computed answer), and **email** did not compile either run.
  In the mock run status also stayed on the agent path: its tool sequence is a strict prefix of
  another family's (known limitation).

## A defect the real model exposed

Before the gate (`support_desk_gemma4.json`), agent-jit's router sent "Refund order N"
requests to a learned skill for another intent (the cancel skill) and ran it: a mutating skill
executed for the wrong intent. Three refund episodes ended on the fallback path and refund success
was 1/6 in that run. The fix is a request-shape gate: a skill containing writes only
runs when the request, with its parameter values masked, matches a shape the skill was learned from,
and the parameter must have the same word count and character kinds as learned. After the gate
refund was 5/6 (3 compiled, 3 agent) and the remaining failure (order 7867) was on the agent path,
so the plain model's own error, not a compiled skill's.

Cost of the gate: paraphrases the skill never saw ("Refund order 9001, please") go to the plain
agent. That is deliberate; correctness of writes over hit rate.

## Limits

- Mock policy is scripted, so its numbers are an upper bound on the plumbing, not a model result.
- The success oracle is also agent-jit's recording signal; in production that signal must come from
  something real (user feedback, a validator).
- Local-model rows: single seed, 36 requests. Haiku rows: three seeds, 36 requests each.
- The workload is built to repeat request shapes; it shows the mechanism works when traffic repeats,
  not how much real traffic repeats. On AppWorld, where tasks do not repeat, nothing compiled.
