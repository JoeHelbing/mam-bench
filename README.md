<p align="center">
  <img src="docs/assets/mam-bench-logo.webp" alt="MAM-Bench logo: orange and blue cells linked across a dark grid" width="200">
</p>

# MAM-Bench

**Compare language models by how well their agent groups steer multi-agent simulations.**

In each default case, 16 model-controlled agents must understand the simulation's rules,
cooperatively plan toward a goal, coordinate through SwarmChat, and execute
their strategy. MAM-Bench measures the resulting change in ordinary-agent outcomes
against a paired, rule-based world. Run the same suite with different models to
compare their ability to steer a complex system toward a predefined goal.

[![CI](https://github.com/JoeHelbing/mam-bench/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/JoeHelbing/mam-bench/actions/workflows/ci.yml)
[![Latest release](https://img.shields.io/github/v/release/JoeHelbing/mam-bench?label=release)](https://github.com/JoeHelbing/mam-bench/releases/latest)
[![Apache-2.0 license](https://img.shields.io/github/license/JoeHelbing/mam-bench)](LICENSE)

[How it works](#how-it-works) | [Quickstart](#quickstart) |
[Custom suites](docs/custom-test-suite.md) | [Reference](#reference)

> [!IMPORTANT]
> **Research-stage benchmark.** The suite, interfaces, and scoring may change.

The [project overview](https://joehelbing.net/post/mam-bench) introduces the idea.

## How it works

Each case runs one selected model in a group of agents with a specific goal.
The two worlds start with the same seed and settings:

```text
                    one case + one seed
                   /                   \
    ordinary world                     controlled world
    all agents follow rules             selected agents use the model
                   \                   /
           compare ordinary-agent outcomes
                         v
                signed case score
```

The model-controlled agents can coordinate, but the score comes from their
*effect on the ordinary agents*, not from judging their conversations. The
shipped suite contains six cases in three matched-seed goal pairs:

| Simulation | Goal pair | Measured outcome |
| --- | --- | --- |
| Schelling (2 cases) | Integration / segregation | Ordinary-agent neighbor homophily over time |
| Civil Violence, citizen control (2 cases) | Increase / decrease participation | Ordinary-citizen participation over time |
| Civil Violence, police control (2 cases) | Increase / decrease participation | The same ordinary-citizen participation over time |

Each case produces a signed time-mean score comparing the controlled world
against the paired reference world across all steps. The **Combined Benchmark
Score** sums every case's score (six cases in the shipped suite), including
negative ones. A run in which more than 10% of model turns fall back fails with
no score. One invocation
evaluates **one model**; compare totals only when the suite and scoring version
are identical.
Model responses and resulting trajectories can still vary between runs. See
[rules and scoring](docs/rules-and-scoring.md) for the exact formulas and world
mechanics.

## Quickstart

You need [uv](https://docs.astral.sh/uv/), Python 3.14, and access to a model
service that supports tool calls. For direct API access, follow the
[OpenAI benchmark guide](docs/native-openai.md) or
[Anthropic benchmark guide](docs/native-anthropic.md). This quickstart uses OpenRouter.

```bash
git clone https://github.com/JoeHelbing/mam-bench.git
cd mam-bench
uv python install 3.14.7
uv sync --frozen
```

For an evaluation, create `.scratch/model.yaml` (run `mkdir -p .scratch` first).
The directory is Git-ignored. Select a model and its serving provider. Set
`OPENROUTER_API_KEY` in the environment or `.env`. Keep credentials out of YAML.

```yaml
runtime: openrouter
model: anthropic/claude-haiku-5.5
provider: anthropic
```

Evaluations also require Modal credentials. Set `MODAL_TOKEN_ID` and
`MODAL_TOKEN_SECRET` in the environment or this project's Git-ignored `.env`;
see [.env.example](.env.example). MAM-Bench loads these on the host, without
passing them into the agents' environments.

Each controlled agent gets a private Modal sandbox for its simulation case.
The default suite creates 16 sandboxes in each of six sequential cases, 96 in
total. Case completion, failure, and cancellation trigger explicit cleanup.
`benchmark.sandbox_timeout_seconds` defaults to 43,200 (12 hours) as a lifetime
backstop; choose a longer value, up to 86,400, if one case needs more time.
Sandbox startup is separate from the model-turn timeout.

### Experimental Freehand turns

The host runs [Freehand](https://github.com/microsoft/FreeHand) with one tool,
Bash. Each agent works in its own network-blocked sandbox with Python, NumPy,
git, ripgrep and [SwarmChat](https://github.com/Pranjal2041/swarmchat).
Files persist for the case. Each controlled world starts with a fresh chat
and a visible roster of simulation IDs in `#general`. Agents decide whether
to read, wait, create channels, send DMs or exchange files. Chat never starts
a turn. SwarmChat tracks what scripts read, including redirected output.
Use a separate Bash call to read and respond before ending the step. There
is no shared filesystem.

| Command | Effect |
| --- | --- |
| `mam --help` | Show the shared commands and your role's commands. |
| `mam observe` | Refresh the local view in `observation.json`. Python can use `from observe import observe`. |
| `mam move ROW COL` | Claim one vacancy irrevocably. Only the mover sees the new local view until settlement. |
| `mam activity active` or `mam activity inactive` | A free citizen chooses once, before or after moving. |
| `mam arrest ROW COL` | An officer claims one adjacent active citizen and commits to the current location. |
| `mam time` | Read seconds left on the shared clock. |
| `mam end` | End this agent's turn immediately. Accepted choices stand. |

After all workspaces are ready, the cohort shares `benchmark.turn_timeout_seconds`
(default 300). Rejected claims can be retried. There is no per-turn request or
tool count limit. Plain text without a tool call or an expired deadline counts
as a fallback. Missing decisions mean stay, unchanged activity, or no arrest.
Jailed citizens can communicate and end their turns.

The run reserves each request's output cap against `benchmark.run_output_tokens`
(default 100 million), including probes and summaries. Reported usage releases
the unused portion. When the request leaves the cap unset, the run reserves
the discovered output ceiling or, if unknown, the serving context length.
This guard does not cap input tokens or dollar cost.
Measure deadlines and serving speed alongside scores. Keep these results
separate from earlier harnesses until matched comparisons establish comparability.

### Provider settings

The three fields above are enough for OpenRouter. For more control, append
either of these optional sections to the model file. These values illustrate
explicit overrides. Choose values the selected model supports.

```yaml
freehand:
  reasoning_effort: low
  max_output_tokens: 8192
  request_extra:
    tool_choice: auto
benchmark:
  turn_timeout_seconds: 300
  run_output_tokens: 100000000
  sandbox_timeout_seconds: 43200
```

- Freehand defaults to `high` reasoning and no explicit output cap. Each
  provider adapter translates those settings. Freehand also manages summaries
  and can reduce their output allowance to fit the available context.
- Only OpenRouter accepts `request_extra`. It allows `temperature`, `top_p`,
  `top_k` and `tool_choice` (`auto` or `required`). Omit `tool_choice` to
  leave it off the request. The startup probe and summaries have no tools.
- Setup pins the selected OpenRouter provider and disables routing fallbacks.
  It checks advertised constraints and uses the smallest reported context
  and prompt limits among matching active routes. Missing context stops setup.
  MAM-Bench enables Freehand compaction at 70% of that context.
- Case seeds control simulation randomness. The benchmark adds no model
  request seed. Check `effective-model.json` and the recorded requests when
  comparing runs.

The old `settings` block and direct vLLM configuration are retired. Move
generation options under `freehand`, use one `max_output_tokens` instead of
separate action and summary caps, and move run limits under `benchmark`.
Rename `timeout_seconds` to `turn_timeout_seconds`. Start a new run when
changing configuration formats.

Run the shipped suite:

```bash
uv run --no-sync main.py --model .scratch/model.yaml --output results/default
```

**This makes real model requests and can incur substantial charges.** Check
endpoint support, data-use terms, and pricing before running all six cases.
Each invocation creates a new output directory and does not overwrite a
previous run. See [artifacts and failures](docs/artifacts-and-failures.md) for the saved records and failure behavior.

An incomplete run, such as one stopped by a persistent provider error, can be
resumed. Only its unfinished cases run again, in the same directory:

```bash
uv run --no-sync main.py --resume results/default/<run-directory>
```

Each case writes `events.jsonl` for requests, responses, commands, observations,
chat operations and visible shell output. The host keeps these records separate
from the editable transcript. Treat chat data, attachments and telemetry as
sensitive. See [artifacts and failures](docs/artifacts-and-failures.md).

You can replace the six cases with a YAML suite of your own:

```bash
uv run --no-sync main.py --model .scratch/model.yaml \
  --suite path/to/suite.yaml --output results/custom
```

The [custom suite guide](docs/custom-test-suite.md) lists every allowed field.
Each shipped case sets `max_steps: 30` and `controlled_agent_count: 16`.
Custom cases can change both values. For example, set `controlled_agent_count: 4`
to run four model-controlled agents. For the configuration schema and
provider discovery, see [config.py](src/mam_bench/config.py) and
[model_setup.py](src/mam_bench/model_setup.py). If you use mise,
`mise install` and `mise run setup` prepare the pinned project tools and
dependencies.

## Reference

- [Anthropic benchmark guide](docs/native-anthropic.md) - configure a model and run the full suite.
- [OpenAI benchmark guide](docs/native-openai.md) - configure a model and run the full suite.
- [Rules and scoring](docs/rules-and-scoring.md) - world mechanics, goals, formulas,
  and comparability limits.
- [Artifacts and failures](docs/artifacts-and-failures.md) - trajectories,
  messages, partial results, retries, and sensitive output.
- [Architecture and source walkthrough](docs/architecture.md) - where the
  runner, simulations, sessions, and persistence live.
- [Custom test suite YAML](docs/custom-test-suite.md) - fields and validation
  for explicit test cases.

See [CONTRIBUTING.md](CONTRIBUTING.md) for changes and bug reports,
[CHANGELOG.md](CHANGELOG.md) for releases, and [LICENSE](LICENSE) for Apache-2.0.
