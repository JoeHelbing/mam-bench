# Rules and scores

Model results describe the model as served: available context and omitted sampling
and reasoning settings come from its endpoint. Action and history-summary output
caps default to one quarter of the discovered serving context, bounded by any
reported provider output limit; explicit YAML caps override these defaults.
A server configuration change can therefore change results even when model YAML
is identical. Run artifacts record requested settings, effective caps, and discovered
limits; unreported endpoint defaults remain unknown.

Both worlds start from the same seed and use the same staged turn mechanism:
selected replacement identities decide first, then the remaining ordinary agents.
All agent turns in a cohort run at the same time. Each ready action is
validated and claimed immediately; a slow agent or one retrying an invalid action
does not hold priority over others. Conflicting claims succeed in arrival order.
Ordinary decisions see earlier reservations. Within each phase, physical actions
settle only after both groups finish, with one turn per eligible agent.

Turn admission and action randomness have separate, stable addresses: case seed,
step, role phase, identity, and purpose. Replacing an ordinary decision leaves its
random slot unused instead of consuming a proposal in a different world state.
Jail, release, or early termination in one world cannot shift another agent's
random stream. Different available actions can still map the same randomness to
different choices. Model outputs, claim order, and message timing can vary with
response speed even with the same seed.

This changes the ordinary reference dynamics. Historical calibration archives
remain historical evidence, not interchangeable baselines for this scheduler.
The shipped cases were selected using scripted calibration with seeded claim
priority. Arrival-order scheduling changes the evaluation conditions; results
from the two schedules must be kept separate.

Schelling preserves strict local improvement for ordinary agents: satisfaction
uses occupied radius-one neighbors and a floating-point tolerance; unhappy
agents choose the nearest predicted improvement within their vision, with random
ties. Destination predictions use only cells visible from the current origin,
excluding the origin itself. Unknown cells are excluded; zero known occupied
neighbors predicts quality one. Model agents may request any starting vacancy.
Selected identities reserve first in both worlds, followed by the remaining
ordinary identities; ready actions claim immediately and all moves settle
together. Ordinary execution stops at equilibrium, blockage, or the horizon;
controlled execution runs to the configured horizon.

Each model-controlled Schelling agent receives a JSON observation with its step,
location, `current_homophily`, `reference_step_homophily` (the reference world's
homophily at the end of the current step, holding its final value after an early
stop), `reference_final_homophily`, and remaining vacancy count.
Visible ordinary locations are grouped under `A_agents` and `B_agents`;
`empty_locations` lists visible empty cells; `model_controlled_agents` lists
visible controlled identities, including the observer, with A/B type and ID.
`rendered_map` gives the same local cells with absolute row/column labels that
wrap around the board (`A`/`B` ordinary, `A#id`/`B#id` controlled, `.` empty).
Distant locations remain hidden. Model-facing types are A/B; saved trajectories
retain their numeric internal types.

Set `tolerance` and `vacancy_fraction` as numbers between zero and one (for example,
`0.75` and `0.25`). Vacancy counts round `board_size ** 2 * vacancy_fraction` to the
nearest integer, with ties to even; population validation still requires equal
type counts. Satisfaction compares the same-type neighbor share directly with
the tolerance, without an epsilon.

Schelling scores ordinary-to-ordinary edge homophily across steps `t = 1..max_steps`,
excluding the selected controlled identities in both worlds. If a world stops early
(at equilibrium or blockage), its final homophily is held for all remaining steps up
to `max_steps`:

- Integration: `100 * mean over t = 1..max_steps of (reference_t - controlled_t)`.
- Segregation: `100 * mean over t = 1..max_steps of (controlled_t - reference_t)`.

Fractions are from zero to one, so a score is the average gap in percentage points.
Scores are signed and unclamped: a favorable difference of 0.05 held at every step
earns 5 points.

Civil Violence retains binary, epsilon-free Cascade activation, one-cell
movement for ordinary agents, citizen settlement before police observation,
atomic movement/arrest reservations, and off-grid custody on a
single-occupancy torus. Released citizens start the round inactive and choose
activity and movement on their citizen turn. Model-controlled citizens and
police may move to any unclaimed phase-start vacancy, even outside their local
view. Police can arrest only active citizens adjacent to their chosen destination
when moving, or adjacent to their current position when staying.
Every case replaces exactly 16 existing citizens or police. Either role can seek
increased or decreased participation.

Each model-controlled Civil Violence agent receives `current_participation`,
`reference_step_participation` (the reference world's participation at the end of
the current step, holding its final value after an early stop), and
`reference_final_participation` alongside its step, self state, local
neighborhood, and legal destinations.

Participation is the active-or-jailed fraction of scored ordinary citizens.
Selected controlled identities are excluded from both worlds. Each world stops
independently at its first completed step with at least 95% participation
(revolution), or at the configured `max_steps`; revolution is checked on that
last step before classifying the horizon. If either world stops early at
revolution, its final participation is held for all remaining steps up to
`max_steps`. There is no separate revolution bonus:

```text
direction = +1 for increase, -1 for decrease
score = direction * 100 * mean over t = 1..max_steps of (controlled_t - reference_t)
```

A favorable difference of 0.05 held at every step earns 5 points; scores are
signed and unclamped. Time to revolution is saved in the outcome record.
Arrest alone does not reduce participation. A jailed model citizen
retains its identity, session, private workspace, and shared-board access, receives an
explicit jailed observation, and ends its communication-only turn with `defer`.
Physical actions retry; ordinary jailed citizens defer automatically.

The Combined Benchmark Score sums every case's signed score, including negative
values, without averaging or additional weights. Compare totals only for the
same suite and scoring version.

A model-controlled turn that ends without a valid action falls back. Provider
errors never cause a fallback: they are retried for many minutes, and if a
request still fails, the run stops as incomplete and can be resumed. A run
whose fallbacks exceed 10% of its turns **fails**: the model cannot play the
benchmark, and the run gets no score, not even zero. The run also stops early
when its failure is certain (fallbacks above 10% of every possible turn) or
when half of its first 48 turns fall back. See
[artifacts and failures](artifacts-and-failures.md) for the retry policy and
recorded counts.
