# Limits

- Not exactly-once: a crash can leave a call `unknown`, and resuming after a process crash is not
  supported.
- A fallback agent that repeats a write with *different* arguments is not caught.
- A condition the traces never read cannot be guarded. Numbers are guarded only by type and sign,
  so a threshold such as "under 30 days" read from a tool is not checked.
- With few traces a value can coincide by chance. Writes refuse the cases it can detect (a request
  value that also appears in an earlier output, two output fields with the same value, a numeric
  constant), but a coincidence across only two traces can still bind to the wrong source.
- An id written with a prefix (`ORD-9001` for tool value `9001`) binds only when every trace uses
  the same prefix. Numbers written like `1,234` are not matched in requests, so those requests go
  to the plain agent.
- Traces recorded before milestone 2 carry no schema hashes, so they are never used for compiling.
- Branching refuses when two different values both separate the groups (a coincidence is likelier
  than a decision) or when a write happens before the branch value is read.
- Branches need a categorical discriminator: a boolean or a short, digit-free string read in a step
  before the groups diverge. A request kind whose tool sequence is a strict prefix of another's
  cannot be separated and is refused as ambiguous. The router runs a skill only for a request whose
  wording (with parameter values masked) matches one it was learned from, and a branched skill with
  a writing branch is refused unless all its groups were worded alike, so a paraphrase goes to the
  plain agent. Fallback runs are never compiled.
- Loops over lists are not compiled. A *read* argument may be taken from a list item past the first
  (for example the password of one account in a list of accounts); the item's fields are then guarded
  so a reordered list fails a guard. This is refused unless some field of the item is identical in
  every trace. The item is still found by position: if two items share that identifying value, the
  guard cannot tell them apart (a known limitation). A *write* argument is never taken from a later
  list item directly.
- A value the model computed itself (a maximum, a sum, a choice among items) is not traceable to any
  tool output, so a step that passes it on is refused.
- Retried runs (a failed step followed by a retry) are not compiled.
- A request value that also appears in an earlier tool output is refused for writes (the source is
  ambiguous), except when the output merely echoes the request value.
- Bookkeeping that fails after a run's tools already ran (an unsavable trace, a compile error) is
  reported in `Wrapped.problems` / `Wrapped.refusals`, never raised.
- Skills live as long as the `Wrapped` object; one database file is assumed to serve one agent.
- A tripped circuit breaker is not re-armed by hand; only new evidence (a new request kind or a
  schema change) produces a new skill. The router cost used by the ROI gate is an estimate until
  real runs have been observed.
