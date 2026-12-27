# Artifacts and failures

```text
<output>/<timestamp>-<uuid>/
  config.json                   # original requested model and suite
  effective-model.json          # requested settings, request setup, serving facts
  probe.jsonl                    # tool-free startup requests and responses
  budget.jsonl                   # output reservations and refunds across attempts
  attempts.jsonl                # one record per attempt: source commit, cases run
  completed-cases.jsonl         # attempt, fallback counts, and result per case
  benchmark.json                 # complete runs only; calculated total_score
  failure.json                   # failed runs, when storage permits
  attempts/001/                  # resumed runs only: an earlier attempt's leftovers
    failure.json
    telemetry/
    cases/002/                   # the unfinished case, as that attempt left it
  telemetry/
    traces.jsonl                 # benchmark spans
    logs.jsonl                   # correlated package logs
    metrics.jsonl                # input and output tokens, delta temporality
  cases/001/
    config.json
    ordinary.jsonl
    controlled.jsonl
    ordinary-outcome.json         # retained even if the controlled world fails
    controlled-outcome.json
    result.json                  # one simulation-owned result, including score
    agents/<id>/                 # Freehand state, transcript, journal
    chat/                        # private SwarmChat store and attachments
    events.jsonl                 # host-side interaction log
    turns.jsonl                  # every completed model turn
    failure.json                 # failed case, when storage permits
```

Each trajectory starts with initialization, then appends every completed step
immediately after settlement. Civil Violence writes one state per full cycle,
not separate phase snapshots. States contain stable identities, locations,
simulation-specific state, and intermediate measurements. Case results contain
the exact settings, scored/controlled identities, both outcomes (reference and
controlled), and the case score. Those same result objects feed
saved and displayed totals.
The effective setup records Freehand settings and discovered constraints.
Freehand translates the requested options into provider-specific fields.
For OpenRouter, `advertised_reasoning` records
the catalog's reasoning options beside the requested effort, and an unadvertised
effort logs `reasoning_effort.unadvertised` without stopping the run, because
OpenRouter can remap such efforts silently. Before any case starts, a tool-free
probe must succeed. A provider error stops setup with kind
`provider_probe` and the provider's reason.

## Reconstructing a turn

Group `events.jsonl` by `step` and `agent_id`, retaining file order.
Compare the initial view and accepted `mam` commands with the final trajectory.
Chat requests and responses show what scripts accessed. A shell result shows
the output returned to Freehand (first 65,536 bytes plus exit status).
Only subsequent model request bodies show what was submitted for inference.
History edits and summaries can change those bodies. The host record survives
edits to the workspace transcript. A request can still fail or be interrupted.

SwarmChat stores messages, edits and shared files by case. Channels and direct
messages follow SwarmChat membership rules. The relay accepts requests up to
6 MiB, with a 4 MiB per-file limit and 64 MiB storage quota per account.
Keep this directory private, including account data and the server's keys.

SwarmChat advances read state on the script's acknowledgment. A script can
redirect a read, print just an attachment ID or truncate the post. The
receipt alone establishes neither model delivery nor file access. For a
command that ends the turn, inspect `closing_output` on the `mam end` event
and compare it with the next step's request.

`turns.jsonl` gives the shared monotonic deadline, elapsed seconds, reason
and per-turn usage. Check `cost_known` before interpreting a cost estimate.
The CLI also writes OpenTelemetry logs, metrics and the enclosing run span.
Use response events for individual request timing and reported usage.

## Incomplete runs and fallbacks

An explicit `mam end` succeeds even when an agent chooses no actions. A plain
reply, refusal, context stop or deadline without an explicit end counts once
against qualification. Accepted claims and delivered messages stand.
Freehand handles transient errors and retries within the turn deadline.
When OpenRouter reports HTTP 429 with `engine_overloaded` and no usable
`Retry-After`, MAM-Bench supplies a random delay of 12 to 23 seconds to stagger
retries. Freehand keeps its retry limit and honors any valid server delay.
A surfaced provider error aborts the run as incomplete. When the deadline wins
the race with a pending request, that turn expires. The host cannot infer
whether serving latency or model behavior was responsible.

Each attempt reserves its output cap before dispatch. An uncapped request
reserves the discovered output ceiling or, when unknown, the context length.
The run refunds the difference when usage arrives. Calls interrupted before usage arrives retain
the reservation. Resume reads the same ledger, including failed attempts.
An exhausted budget stops the run without a score. A new allowance requires
a new run. Missing failure records are possible after a disk or process failure.

## Resuming an incomplete run

`main.py --resume <run-directory>` continues an incomplete run in place. It
reruns only the cases missing from `completed-cases.jsonl`, each in a fresh case
directory, and leaves completed cases' artifacts unchanged. The final
`benchmark.json` sums every case's `score`, whichever attempt produced
it. Cases are independent and seeded, so only the model's own responses can
differ from an uninterrupted run.

Resume refuses, and leaves the directory unchanged, when:

- the run is complete (`benchmark.json`) or failed (`failure.json` status
  `failed`); both results are final;
- it has no `attempts.jsonl`: it stopped before its first case, or predates
  resume support;
- the current code reads `config.json` differently, for example after a
  settings field or default changed;
- the model's serving setup changed: the model selection with resolved
  settings, and `setup` in `effective-model.json` (context window, completion
  token parameter, `tool_choice` support), must match the first attempt. Another
  provider is a new run.

Before rerunning, resume moves the previous attempt's `failure.json`,
`telemetry/`, and unfinished case directories into `attempts/<n>/`, where `n` is
that attempt's number. Each attempt appends a record to `attempts.jsonl`: its
number, start time, source `commit`, `dirty` (uncommitted changes; both are
`null` outside a Git checkout), and the cases it set out to run. Each
`completed-cases.jsonl` record names the `attempt` that produced it, and run
`failure.json` names the attempt that stopped. A different or uncommitted source
version does not block a resume: it logs `resume.code_changed`, and the records
show which code produced each case. Check them before comparing scores.

Fallback qualification spans attempts. Each `completed-cases.jsonl` record
holds that case's `fallbacks: {turns, fallbacks}`. A resume restores the counts
from those records and discards the unfinished case's partial turns, so the 10%
rule judges the whole run as if it were uninterrupted.

A killed process leaves no `failure.json`; such a run can still be resumed.
Nothing detects a run that is still in progress, so never resume one.
