# Support-desk workload results

AppWorld gave no savings result (see [appworld-results.md](appworld-results.md)), so this workload
repeats the *same* request shapes with different ids. Every number below is read from a JSON in
`benchmarks/results/`; reproduce with `benchmarks/support_desk_eval.py`.

Setup: 36 requests (6 types x 6, seed 11), a fresh sqlite desk per episode, success = database state
or answer text (an oracle, also used by agent-jit as its recording signal). Types: refund, status,
cancel, notify, email, count. The count answer is computed by the model; a skill for it keeps every
read and phrases the answer with one LLM call, or stays on the agent path.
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
| gemma4:e4b, final code (dcce3d6) | plain | 31/36 | 0% | 38,976 |
| | exact cache (never hits; same work as plain) | 32/36 | 0% | 39,534 |
| | semantic / loop cache | 8/36 | 83% | 6,874 (wrong answers) |
| | jit | 33/36 | 39% | 30,458 (-22% vs plain) |

Files: `support_desk_mock.json`, `support_desk_gemma4.json`, `support_desk_gemma4_gated.json`.
Local-model tokens are the server's counts; Ollama's `prompt_eval_count` excludes a cached prefix,
so absolute token figures for the local model are approximate. One seed, one model, one run each. Run-to-run noise is visible: "plain" and "exact cache" do the
same work on a miss, yet scored 31/36 vs 32/36 and 38,976 vs 39,534 tokens (the local model is not
bit-reproducible even at temperature 0). Read differences of one episode or about 1.5% as noise. The
local-model results were produced at commit dcce3d6 (see `meta.git_commit` in the JSON); the mock and
pre-gate rows come from the earlier commits named in their sections.

## Haiku 5.5, three seeds

Same workload, plain agent vs agent-jit, `--llm haiku --budget-usd 0.15` per system, seeds 11, 12, 13
(different request sets and order), commit dcce3d6. Files: `support_desk_haiku_seed{11,12,13}.json`.

| Seed | plain success / tokens / est. USD | jit success / tokens / est. USD | jit hit rate | Tokens | USD |
|---|---|---|---|---|---|
| 11 | 36/36, 99,338, $0.00624 | 36/36, 80,156, $0.00590 | 28% | -19.3% | -5.4% |
| 12 | 36/36, 99,331, $0.00618 | 36/36, 78,216, $0.00590 | 31% | -21.3% | -4.5% |
| 13 | 36/36, 99,310, $0.00613 | 36/36, 66,677, $0.00564 | 53% | -32.9% | -8.0% |
| mean | 108/108, 99,326 | 108/108, 75,016 | 37% | -24.5% | about -6% |

**Read the dollar column, not just the token column.** The token count adds uncached input, cache
reads and output. Most of plain's tokens are cache reads, which cost a tenth of uncached input, and
agent-jit makes slightly more calls in seeds 11 and 12 (101 vs 96) with more uncached input (about
26.6-27.3k vs 23.1-23.2k, because the router prompt is not cached). So the saving that matters for a
bill is about 4% to 8%, much smaller than the token figure. Which of the two is the honest headline
depends on how the provider's cache behaves in your deployment; both are reported. The estimates
come from token usage at list price, not billing, and cache state depends on what ran before, so the
dollar column is itself approximate.

Success is identical (108/108 for both). Compile cost is 0 tokens. About 10 to 19 of 36 jit episodes
per seed took the compiled path; a compiled episode still costs 236 to 1,049 tokens because some skills
need one LLM call to phrase the answer. Savings vary by seed (19% to 33% in tokens) with how many
repeats of each request type a seed contains; three seeds show the spread, not a confidence interval.
The estimated spend of the six runs is $0.036 (about $0.07 for this and the earlier Haiku pass).

## What the numbers say

- **Cheap caches are fast and wrong.** The semantic and loop-replay baselines hit on 83% of
  requests and succeed on 22%: "Refund order 7867" is close to "Refund order 2688" lexically, and the
  cached answer or replayed call acts on the old id. This is the failure mode agent-jit targets.
- **agent-jit saved about 22% of tokens on the local model at equal or better success** (33/36 vs
  31/36 for the plain agent). A single run on one seed cannot separate the success difference from
  noise (see the note on run-to-run variation).
- **Which types compile depends on the model's tool sequences.** On gemma, count and email stayed on
  the agent path; on Haiku, count compiled in 2 or 3 of 6 requests per seed and email in seed 13.
  In the mock run status stayed on the agent path because its tool sequence is a strict prefix of
  another family's (known limitation).

## A defect the real model exposed

Before the gate (`support_desk_gemma4.json`), agent-jit's router sent "Refund order N"
requests to a learned skill for another intent (the cancel skill). Three refund episodes ended on
the fallback path and refund success was 1/6 in that run. A mutating skill was being selected for
the wrong intent; the status guard on the order data caught it in these runs, but only by luck of the
data, which is what the gate removes. The fix is a request-shape gate: a skill containing writes only
runs when the request, with its parameter values masked, matches a shape the skill was learned from,
and the parameter must have the same word count and character kinds as learned. After the gate
refund was 4/6 to 5/6 across the two post-gate runs, and the remaining failures were on the agent
path, so they are the plain model's own errors, not a compiled skill's.

Cost of the gate: paraphrases the skill never saw ("Refund order 9001, please") go to the plain
agent. That is deliberate; correctness of writes over hit rate.

## Limits

- Mock policy is scripted, so its numbers are an upper bound on the plumbing, not a model result.
- The success oracle is also agent-jit's recording signal; in production that signal must come from
  something real (user feedback, a validator).
- Local-model rows: single seed, 36 requests. Haiku rows: three seeds, 36 requests each.
- The workload is built to repeat request shapes; it shows the mechanism works when traffic repeats,
  not how much real traffic repeats. On AppWorld, where tasks do not repeat, nothing compiled.

## Review of this branch (what changed after it)

A review of the finished branch found two cases where a compiled skill could write the wrong thing, both
fixed with a failing test first (`tests/unit/test_review_fixes.py`):
- A branched skill chosen by data (delivered order -> refund, processing -> cancel) could run the
  refund branch for "Cancel order N". Now refused unless every group was worded alike.
- A value bound to a later list item with no stable identifying field could pick the wrong item
  after a reorder. Now refused. Identification is still positional plus an equality guard, so two
  items sharing the identifying value are not distinguished (known limitation).
Also: every skill, not only writing ones, is now routed only for a request worded like the ones it
learned from, and a skill built without the `has_writes` flag counts as writing. All results above
that carry commit dcce3d6 were produced after these fixes; the mock and pre-gate rows were not rerun.
