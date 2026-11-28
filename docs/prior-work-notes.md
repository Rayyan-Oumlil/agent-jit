# Prior-work notes (milestone 1, task 1)

Date read: 2026-11-28. Pages were fetched and read through a fetch tool that returns long pages
truncated or summarized, so "not found" below means "not in the text that was read", not "does not
exist". Anything only summarized is marked. None of the three has public code that I could find.

## Verdict

None of the three combines runtime guards, mid-run fallback and write safety. Each has at most one
or two of them, and none documents a no-double-execution mechanism for mutating calls. This is
consistent with the positioning in `docs/PLAN.md` section 2 (re-check before any public claim).

| | Guards | Mid-run fallback | Write safety | Net cost incl. routing | Public code |
|---|---|---|---|---|---|
| ReTrace (2611.14492) | Partial (decision-list guards, load checks) | Paper: hard stop. Article: fallback node | Not found | Partial, no routing | Not found |
| AgentPRO (2611.00628) | Partial (readiness and rewrite guards) | Fallback to original path, not an LLM hand-off | Not substantive | Partial, no routing | Not found |
| SkillCache (2611.10022) | Admission gates only | Yes, per failing step | Not stated | Compile yes, routing no | Not found |

## ReTrace

- Links: https://arxiv.org/abs/2611.14492 (paper, v1, 10 Nov 2026); secondary summary at
  https://dev.to/mech_app_ai/retrace-distilling-agent-workflows-into-planner-free-code-2634
  ("Nov 12", byline mech.app, an editorial site, not the authors).
- Authors: nine, Amazon and Columbia (Hou, Kuo, Bhattacharya, Nama, Gupta, Castillo, Ramachandra,
  Jiang, Carbone).
- Read: the article in full; the paper's abstract, introduction, related work, sections 3.1, 3.2,
  4 and part of 5.1 verbatim. **Not read in full:** the rest of section 5, sections 6 to 8 and the
  appendices (summary only); the last 17k characters were not read.
- What it does: from an SOP and a few logged runs, extracts the condition behind each step from the
  agent's reasoning, merges them into a rule document, and generates an executable workflow in
  which code, not an LLM, picks the next step. Reported: 24% lower cost per task on 79 production
  procedures; 75.8% vs 80.6% task success on tau2-Bench.
- Guards: each workflow is a decision list, "the first rule whose guard holds" runs. Load and
  "no planning call" checks before deployment. The paper says neither check establishes task
  correctness. The guards come from the agent's stated reasoning, not from inference over tool
  outputs (agent-jit synthesizes them from values across traces).
- Fallback: the paper text read says that if no rule applies the workflow "stops as incomplete and
  never asks an LLM for a step". The dev.to article describes a `fallback_to_agent` node. The two
  disagree and the paper's full text was not read, so this stays **open**.
- Writes: nothing found on idempotency, retries or double execution; section 8 (not read verbatim)
  reportedly recommends human review.
- Cost: construction model calls and per-task cost are reported; the caption calls construction
  counts a lower bound. No routing cost (it has no router). Total including trace collection and
  repair not found.
- Code: none found.

## AgentPRO

- Link: https://arxiv.org/abs/2611.00628 (v1, 31 Oct 2026, cs.SE). Authors: Jie Ren, Zheng Wang.
- Read: abstract page and the first ~40k of ~97k characters of the HTML. **Evaluation, related work
  and references were only summarized.** The PDF was not read.
- What it does: a compiler framework for plan-and-execute agents on AppWorld, with a hierarchical IR
  and three mechanisms (JIT, adaptive, PGO). Reports 41.85% lower mean tokens on 115 tasks.
- Guards: "runtime guards check state-dependent assumptions and retain fallback paths"; concrete
  guards are per optimization pass (readiness, read reuse only for identical GET results).
- Fallback: to the original (unoptimized) path; PGO falls back to discovery. Not framed as handing
  a half-finished run to an LLM agent with synthetic tool history.
- Writes: preserves "effect ordering" and avoids replaying committed effects; no explicit
  mechanism for double execution or failed writes found.
- Cost: includes optimization, regeneration and recovery cost; profile acquisition reported
  separately. Routing cost not found.
- Code: none found.

## SkillCache (arXiv 2611.10022)

- Link: https://arxiv.org/abs/2611.10022 (v1, 5 Nov 2026, NVIDIA authors, cs.SE). Title: "How Much
  Skill Orchestration Can LLM Agents Compile Away?"
- Read: abstract and about 80k characters of the HTML verbatim (sections 1 to 10). **Appendices
  only summarized; the last ~15k characters not read.** PDF not read.
- What it does: after one completed skill-guided run, a compiler agent turns the trace into a
  "capsule" of programs and steps, replayed by a plan executor that returns to the model only when
  needed. 87 SkillsBench tasks with Claude Code: 81% fewer warm-run tokens (Sonnet), 74% (Opus).
- Guards: three admission gates (dataflow, program checks, end-to-end replay in a sandbox). No
  per-run output validation beyond exit status and declared outputs. The paper itself reports
  capsules that hard-code request values and pass the gates.
- Fallback: yes. A failing program is handed to the model, the rest of the plan stays compiled
  (11 of 481 warm executions of hybrid capsules).
- Writes: no read/write classification, no replay policy for writes. A later `continue` "reruns the
  interrupted program", with no statement about side effects.
- Cost: compile cost reported ($67 Sonnet, $116 Opus for 87 tasks) and amortized (repaid after
  1.1 to 1.5 reuses). Routing and retrieval cost not tested.
- Code: none found.

## What this means for agent-jit

- Do not claim "nothing has guards" or "nothing falls back". SkillCache falls back per step,
  ReTrace and AgentPRO have guards of a kind.
- The defensible gap, to re-check before any public claim: guards inferred from tool outputs across
  traces, a runtime fallback that hands the LLM synthetic tool history, an explicit write-ahead
  journal and no-double-execution rule, and net cost that includes the router.
- SkillCache's reported hard-coded-value failure is a reason to keep agent-jit's rule that a
  varying mutating argument without provenance blocks compilation.
- Cite all three; treat SkillCache as the closest baseline to discuss.
