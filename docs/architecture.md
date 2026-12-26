# Source walkthrough

For either simulation, start at [main.py](../main.py): parse an explicit model file
and suite, then [config.py](../src/mam_bench/config.py) validates the complete nested
configuration with one model-YAML record, rather than separate provider-selection
classes. [model_setup.py](../src/mam_bench/model_setup.py) discovers serving
constraints from vLLM or OpenRouter and looks up native context sizes in
genai-prices. The runner builds one [provider](../src/mam_bench/runtime.py)
per run and a fresh case runtime per simulation. Freehand formats requests and
interprets replies. Async OpenAI and Anthropic clients send non-streaming
requests on the host. Each request reserves its output allowance before
concurrent work can spend it. The host retains provider credentials.

For Schelling, [simulation.py](../src/mam_bench/simulations/schelling/simulation.py)
constructs two distinct worlds through the same constructor, executes its single
step loop for each, and writes initial/completed states. Its
[board](../src/mam_bench/simulations/schelling/board.py) owns spatial state and
measurements. Persistent [agents](../src/mam_bench/simulations/schelling/agents.py)
choose actions; the simulation validates/reserves and settles them. Its
[result](../src/mam_bench/simulations/schelling/results.py) calculates the signed
time-mean score.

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

Both use [sessions.py](../src/mam_bench/sessions.py) for individual model turns,
private history/workspaces, and communication. Instructions carry identity, goal,
and standing rules; user inputs contain changing JSON observations. Each
simulation owns legality and settlement. [scheduling.py](../src/mam_bench/scheduling.py)
shares cohort ordering, concurrent admission, failure cleanup, and
addressed random streams. [artifacts.py](../src/mam_bench/artifacts.py) writes supplied
simulation records. The runner retains case
results, and `BenchmarkResult.total_score` sums their scores.

A cohort starts after all [workspaces](../src/mam_bench/sandboxes.py) report
ready. Each Freehand `run_turn` runs in a worker thread. Its only tool dispatches
to [the guest process](../src/mam_bench/guest.py) over Modal stdio. The guest
runs a loopback relay with a fresh token per turn. The host binds the pipe to
the simulation identity and serves the [SwarmChat API](../src/mam_bench/communication.py)
against a per-world store. Only user operations are available. A separate
reader keeps servicing scripts during inference and cancels pending waits on
end or expiry. The private sandbox persists across turns. Chat, observations
and command results are recorded independently of Freehand transcript edits.

See [artifacts and failures](artifacts-and-failures.md) for the research record.
