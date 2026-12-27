# Source walkthrough

For either simulation, start at [main.py](../main.py): parse an explicit model file
and suite. [config.py](../src/mam_bench/config.py) separates the service and model
from optional Freehand generation settings and benchmark limits.
[model_setup.py](../src/mam_bench/model_setup.py) discovers OpenRouter routes
or looks up native context sizes in genai-prices. It validates explicit options
and resolves the provider, context and generation settings once.

The [runner](../src/mam_bench/runner.py) builds one
[Model](../src/mam_bench/runtime.py) per run. The startup probe and every
case share this model and its output ledger. Each Freehand agent uses the
same configuration. Freehand builds, sends, validates and retries requests
using Chat Completions for OpenRouter, Responses for OpenAI, and Messages
for Anthropic. The host keeps credentials, reserves output before each
attempt and refunds unused tokens when usage arrives. The OpenRouter
adapter checks for errors inside HTTP 200 replies and preserves missing
usage so the ledger can retain the reservation.

Both simulations use the same [Board](../src/mam_bench/board.py) in each
world. It owns placement, wrapped coordinates, occupancy, vacancy claims,
private views and movement settlement. The shared player in
[sessions.py](../src/mam_bench/sessions.py) parses `mam move ROW COL` and
calls the Board directly. A rejected move leaves the agent free to retry.
The Board size comes from the Test Case.

For Schelling, [simulation.py](../src/mam_bench/simulations/schelling/simulation.py)
runs each world for the full horizon. Its
[agents](../src/mam_bench/simulations/schelling/agents.py) choose actions.
After settlement, [metrics.py](../src/mam_bench/simulations/schelling/metrics.py)
counts neighbors and computes satisfaction once for the settled grid.
Ordinary agents reuse those counts while consulting the live Board for
vacancy claims. Homophily still excludes the fixed replacement identities.
The [result](../src/mam_bench/simulations/schelling/results.py) calculates the
signed time-mean score.

For Civil Violence,
[simulation.py](../src/mam_bench/simulations/civil_violence/simulation.py) follows the
same evaluate/run/step path. One citizen-then-police sequence serves both worlds.
Persistent [agents](../src/mam_bench/simulations/civil_violence/agents.py) use
citizen and police role bases with ordinary and model-controlled variants.
Ordinary proposals remain combined. Models claim a move independently of
activity or arrest. An arrest fixes the officer's location. Jailed citizens
can use the workspace and chat. The simulation applies custody and settles
each phase before measuring participation. Every world runs to `max_steps`.
Its [result](../src/mam_bench/simulations/civil_violence/results.py) calculates the
signed time-mean participation score through the `score` property.

Both simulations give [scheduling.py](../src/mam_bench/scheduling.py) two
cohorts. It shuffles each with an independent seeded stream, launches the
whole selected cohort, joins it, then runs the remaining ordinary agents.
The reference world uses ordinary policies for both cohorts. The controlled
world runs the selected identities through [AgentSessions](../src/mam_bench/sessions.py).
Each session opens a Board turn for its identity. A failed turn cancels and
joins its peers before the error propagates. The simulations own role actions,
ordinary policies and scoring. [Artifacts](../src/mam_bench/artifacts.py)
retain the case results, and `BenchmarkResult.total_score` sums the scores.

The shared deadline starts after all [workspaces](../src/mam_bench/sandboxes.py) report
ready. Each session combines standing instructions with a new JSON observation.
Each Freehand `run_turn` runs in a worker thread. Its only tool dispatches
to [the guest process](../src/mam_bench/guest.py) over Modal stdio. The guest
runs a loopback relay with a fresh token per turn. The host binds the pipe to
the simulation identity and serves the [SwarmChat API](../src/mam_bench/communication.py)
against a per-world store. SwarmChat applies read receipts when scripts
acknowledge reads. Only user operations are available. A separate
reader keeps servicing scripts during inference and cancels pending waits on
end or expiry. The private sandbox persists across turns. Chat, observations
and command results are recorded independently of Freehand transcript edits.
The guest publishes each complete observation file in host reply order before
returning the corresponding command result.

See [artifacts and failures](artifacts-and-failures.md) for the research record.
