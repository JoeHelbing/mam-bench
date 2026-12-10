# Artifacts and failures

```text
<output>/<timestamp>-<uuid>/
  config.json                   # original requested model and suite
  effective-model.json          # requested settings, request setup, serving facts
  attempts.jsonl                # one record per attempt: source commit, cases run
  completed-cases.jsonl         # attempt, fallback counts, and result per case
  benchmark.json                 # complete runs only; calculated total_score
  failure.json                   # failed runs, when storage permits
  attempts/001/                  # resumed runs only: an earlier attempt's leftovers
    failure.json
    telemetry/
    cases/002/                   # the unfinished case, as that attempt left it
  telemetry/
    traces.jsonl                 # native agent/model/tool spans, including content
    logs.jsonl                   # correlated package logs
    metrics.jsonl                # native GenAI metrics, delta temporality
  cases/001/
    config.json
    ordinary.jsonl
    controlled.jsonl
    ordinary-outcome.json         # retained even if the controlled world fails
    controlled-outcome.json
    result.json                  # one simulation-owned result, including score
    messages.jsonl               # shared message board posts, when any are posted
    turns.jsonl                  # exhausted-turn reason and fallback, when needed
    failure.json                 # failed case, when storage permits
```

Each trajectory starts with initialization, then appends every completed step
immediately after settlement. Civil Violence writes one state per full cycle,
not separate phase snapshots. States contain stable identities, locations,
simulation-specific state, and intermediate measurements. Case results contain
the exact settings, scored/controlled identities, both outcomes (reference and
controlled) and termination, and the case score. Those same result objects feed
saved and displayed totals.
The effective setup records discovered context/capabilities separately from
requested settings. It does not claim to know unreported endpoint generation
defaults. Requested sampling and reasoning values are forwarded verbatim; the
provider accepts or refuses them. For OpenRouter, `advertised_reasoning` records
the catalog's reasoning options beside the requested effort, and an unadvertised
effort logs `reasoning_effort.unadvertised` without stopping the run, because
OpenRouter can remap such efforts silently. Before any case starts, one probe
request with the run's settings must succeed; a refusal stops setup with kind
`provider_probe` and the provider's reason. The probe is not instrumented, so
run statistics exclude it. `logs.jsonl` records each distinct request body once
as `request.wire`, with conversation `messages`/`input` omitted because traces
already hold them. Native CLI telemetry records request/token/cache
usage, including summary calls and requests completed before a later failure.
An absent or zero cache-token count does not establish a measured cache miss.
Native model spans retain per-response usage. Direct library users can
enable telemetry with `collect_telemetry`; simulations do not write a separate
usage artifact.

`Agent.instrument_all()` is the single source of saved agent data: prompts,
replies, returned reasoning, tool arguments/results, and usage. Model-controlled
simulation turns use native streaming; completed responses are assembled into
model spans. There are no separate Harness message snapshots,
stream-event files, or raw vLLM chunks. Instrumentation does not record each
chunk as it arrives, and interrupted streams may lack partial response content.
Compaction does not erase earlier exported spans; nested summary requests are
instrumented too. Session histories remain in memory for execution; shared
message board posts are appended to each case's `messages.jsonl` as they are
posted. Coder commands and file operations appear as native tool spans.
Package logs record session and sandbox IDs for cleanup diagnostics. Workspace
files are not copied into local artifacts and are lost when the sandbox is
terminated; notebook memory tools have been removed.

Every controlled identity owns a separate Modal sandbox for one case, retained
across turns. The custom image is defined in `sandboxes.py`. Project Modal
credentials come from the host environment or `.env` and are not forwarded into
the sandbox. `observation.json` is refreshed before each model turn, and
`observe.py` lets Python code read this same local snapshot. An agent can also
call the ordinary `observe()` tool. Neither grants additional simulation visibility.
Sandbox preparation is outside the model-turn deadline. Cases explicitly
terminate all owned sandboxes on completion, error, or cancellation; the default
12-hour sandbox lifetime is a backstop. Cleanup failures stop a successful case,
or are logged while preserving an existing failure.

Invalid actions receive bounded retry feedback. Exhausted request, tool, output,
or retry budgets select a simulation fallback and retain a diagnostic reason.

Provider errors never cause a fallback. A fallback is an action applied to a
shared world, so a provider fault must not change the outcome being scored.
Transient API errors are HTTP 408/409/429, server errors, connection failures,
request timeouts, and errors streamed inside a successful response. They are
retried in two layers:

1. Each provider client retries the request itself up to 16 times, with
   exponential backoff from 0.5 s doubling to 8 s that honors Retry-After (about
   80-100 s per request).
2. Errors that outlast those retries, including streamed provider errors, retry
   in the same turn after waits of 15, 30, 60, 120, and 240 s. Any successful
   request resets this count.

A request that still fails after the last wait stops the world and the run as
incomplete: `kind: provider` (or `network` or `timeout`), with no total.
[Resume](#resuming-an-incomplete-run) it, or start a new run, perhaps on another
provider. Failed requests still appear in recorded request counts, but transient
retries do not consume the model's 25-request allowance (so a provider error
never converts into a `usage_limit` fallback); total transient retries within
one turn are capped at 25 before stopping the run as incomplete. Incomplete
streamed tool calls receive an explicit not-executed reply before retrying.
Failed requests log their exception type, status code, and retry wait.

Failed tool calls have a cumulative three-failure limit per turn; successful
calls do not reset it. At the limit, `call_error_limit` ends the turn with the
simulation's normal fallback. Each new turn starts with a fresh failure budget.
Tool failures include argument validation, rejected actions, unknown tools, and
reported failures across actions, messaging, and workspace tools. Two rejections
are exempt: a move to a square on the board that is occupied or already claimed
in the step, and an arrest of a citizen another officer claimed first. Another
agent may have got there first, so these get retry feedback without using up the
failure budget. Tool batches
settle before the limit is checked, preserving matching replies and accepted
effects. The limit prevents the next request and does not override an accepted
terminal action.

A run counts its model-controlled turns and fallbacks. It fails when fallbacks
exceed 10% of the turns taken by the end of the run, exceed 10% of every
possible turn (failure is then certain, so the run stops at once), or reach half
of the first 48 turns. Turns already in progress finish and are counted. A
failed run records `kind: model_fallbacks` and `status: failed`: the model
cannot play the benchmark, and the run has no score. Run `failure.json` records
the counts as `fallbacks: {turns, fallbacks}`. Fallbacks within the limit carry
no extra penalty beyond their effect on the world.

Permanent HTTP errors (including invalid credentials or request parameters),
turn deadlines, persistence failures, and simulation defects still stop the
invocation and cancel outstanding turns. Completed records remain available.
Native compaction runs before requests; a server-rejected context overflow
follows normal provider-failure handling. When the model cannot produce a
summary, compaction falls back to keeping only the recent history and the run
continues, with nothing written to `failure.json` or the fallback counts.
Failure records are best effort; failure to write one is logged without masking
the original error. Both run and case `failure.json` retain the error message
and complete traceback, including chained causes. The raised `BenchmarkRunFailure`
also retains the original exception as its cause. Configuration errors print the
original file/YAML/validation details, including invalid values.

INFO logging reports case progress; DEBUG adds session timing and usage.
Native OpenTelemetry spans supply model request and tool timing, including
nested summarizer requests. Set `MAM_BENCH_LOG_LEVEL` to override the YAML
`log_level`. Logs retain complete exception chains and provider error bodies,
including errors received inside successful HTTP streaming responses. Native
spans retain their original error details.

The CLI collects all three telemetry signals locally using standard SDK JSON
exporters. Native instrumentation includes prompts, replies, reasoning, and tool
arguments/results by default, both locally and when sending to Logfire.
Request/tool spans export when they finish; metrics export every 30 seconds and
at orderly shutdown. Read each JSONL record independently;
the console-export JSON is a diagnostic format, not an OTLP protobuf dump.
Native `gen_ai.agent.call.id` identifies an agent call and
`gen_ai.conversation.id` identifies the session. Use these attributes to group
related request and tool spans.

The CLI reads `LOGFIRE_TOKEN` from the environment or the working directory's
`.env` file to enable background OTLP HTTP delivery to Logfire. Environment
values override `.env`, including an empty token to disable cloud delivery.
`LOGFIRE_BASE_URL` follows the same precedence and defaults to
`https://logfire-us.pydantic.dev`; use the base URL for the region of the token.
Keep `.env` private and Git-ignored; put no credentials in YAML or Git.
The startup log records `telemetry.export destination=logfire` or `local` and
the run ID. This reports configuration; exporter failures are logged separately.
Library collection remains local unless `send_to_logfire=True` is requested.
Local collection works without a Logfire account or token. Remote delivery
errors do not fail agent turns; HTTP exports have a three-second timeout.
An abrupt process kill can lose unfinished spans and buffered cloud records.

Each signal already carries the generated `mam_bench.run_id` resource attribute.
Dashboards should select that attribute through a query-backed Logfire variable,
so a new run requires no query edits. For a batch of runs, its launcher can set
one shared `mam_bench.campaign` label in the standard `OTEL_RESOURCE_ATTRIBUTES`
environment variable. The native SDK includes it on traces, logs and metrics;
the benchmark needs no campaign registry, path discovery or new YAML fields.
Use explicit selectors when campaigns overlap. Server/GPU measurements belong
to their host or serving process; a separately observed benchmark status must
not label those measurements as belonging to an old campaign.

For example, a Logfire query-backed list variable named `run_id` can use:

```sql
SELECT otel_resource_attributes->>'mam_bench.run_id' AS run_id
FROM records
WHERE service_name = 'mam-bench'
  AND otel_resource_attributes->>'mam_bench.run_id' IS NOT NULL
GROUP BY 1
ORDER BY max(start_timestamp) DESC
```

Panels filter with `otel_resource_attributes->>'mam_bench.run_id' = $run_id`.
Use the same pattern for an optional campaign label. The dropdown is populated
from recorded data, rather than a maintained list of dated campaign names.
See [Logfire dashboard variables](https://pydantic.dev/docs/logfire/observe/dashboards/#variables)
and [native OTel resource labels](https://opentelemetry.io/docs/languages/sdk-configuration/general/#otel_resource_attributes).

Native telemetry retains conversation content, exception messages, stacktraces
and span status descriptions. Model request parameters and binary content are
not captured. The same records go to Logfire when export is explicitly enabled.

Library imports do not initialize telemetry. `collect_telemetry(directory)`
owns one invocation's process-wide agent instrumentation and scoped package
logging; run independent collection contexts in separate processes. Scientific
results and trajectories retain their existing atomic/checkpoint writes.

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
