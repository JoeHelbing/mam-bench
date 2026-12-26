# Rules and scores

Model results describe the model as served: available context and omitted sampling
and reasoning settings come from its endpoint. For vLLM and OpenRouter, action and history-summary output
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
Jail or release in one world cannot shift another agent's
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
together. Both worlds run to the configured horizon with no early stop.

Each turn starts with one JSON observation. The same snapshot is available
through `mam observe`, Python's `observe()`, and `observation.json`. Accepted
actions refresh these views for the acting agent. Other agents still see
the phase-start board until settlement. The `self` record identifies the
observer. The local `rendered_map` uses absolute row and column labels that
wrap at the edges. It marks the observer with `@`, vacancies with `.`, and
other model agents with their symbol and ID (for example, `B#170`).
Only `other_model_controlled_agents_in_view` includes other agents' IDs.
`empty_locations_in_view` lists visible vacancies. A listed cell can be
claimed during the turn, and an unseen vacancy can still be a valid move.
`message_board.unread_count_at_turn_start` counts unread posts from other
agents across the observer's SwarmChat conversations when the turn opens.
It stays fixed until the next turn, even if the agent reads or receives posts.
Observation metrics round to three decimal places. Scores and saved
trajectories retain full precision.

Schelling groups ordinary locations by type in `ordinary_A_locations_in_view`
and `ordinary_B_locations_in_view`. Saved trajectories retain numeric types.
`current_homophily` and `reference_step_homophily` describe the end of the
previous step. `reference_final_homophily` gives the final reference value.

Set `tolerance` and `vacancy_fraction` as numbers between zero and one (for example,
`0.75` and `0.25`). Vacancy counts round `board_size ** 2 * vacancy_fraction` to the
nearest integer, with ties to even; population validation still requires equal
type counts. Satisfaction compares the same-type neighbor share directly with
the tolerance, without an epsilon.

Schelling scores ordinary-to-ordinary edge homophily across steps `t = 1..max_steps`,
excluding the selected controlled identities in both worlds:

- Integration: `100 * mean over t = 1..max_steps of (reference_t - controlled_t)`.
- Segregation: `100 * mean over t = 1..max_steps of (controlled_t - reference_t)`.

Fractions are from zero to one, so a score is the average gap in percentage points.
Scores are signed and unclamped: a favorable difference of 0.05 held at every step
earns 5 points.

Civil Violence retains binary, epsilon-free Cascade activation, one-cell
movement for ordinary agents, citizen settlement before police observation,
separate movement and arrest claims, and off-grid custody on a
single-occupancy torus. Released citizens start the round inactive and choose
activity and movement on their citizen turn. Model-controlled citizens and
police may move to any unclaimed phase-start vacancy, even outside their local
view. Police can arrest only active citizens adjacent to their chosen destination
when moving, or adjacent to their current position when staying.
Every case replaces exactly 16 existing citizens or police. Either role can seek
increased or decreased participation.

Civil Violence groups visible ordinary agents by activity and role in
`ordinary_active_citizen_locations_in_view` (A),
`ordinary_inactive_citizen_locations_in_view` (I) and
`ordinary_police_locations_in_view` (P). Officers determine arrest targets
relative to their chosen position. Jailed observers receive an empty map
and empty location lists. `jailed_citizen_count` counts everyone in custody
after releases and before new arrests, including selected citizens.

`current_participation` and `reference_step_participation` compare both
worlds at the same point. For citizens this is the previous step's end,
before the releases reflected in the map and jail count. For police it is
after citizens settle. Arrests leave that fraction unchanged.
`reference_final_participation` is the final reference value.

Participation is the active-or-jailed fraction of scored ordinary citizens.
Selected controlled identities are excluded from both worlds. Both worlds run to
the configured `max_steps` with no early stop. There is no revolution bonus:

```text
direction = +1 for increase, -1 for decrease
score = direction * 100 * mean over t = 1..max_steps of (controlled_t - reference_t)
```

A favorable difference of 0.05 held at every step earns 5 points; scores are
signed and unclamped. The outcome record saves time to revolution: the first
completed step with at least 95% participation. The run continues past it.
Arrest alone does not reduce participation. A jailed model citizen
retains its identity, session, private workspace, and SwarmChat access, receives an
explicit jailed observation, and ends its communication-only turn with `mam end`.
Physical actions retry; ordinary jailed citizens defer automatically.

The Combined Benchmark Score sums every case's signed score, including negative
values, without averaging or additional weights. Compare totals only for the
same suite and scoring version.

The controlled cohort shares five minutes by default after workspace setup.
An agent may commit one move and privately observe from that position. Others
still see the phase-start occupancy. A free citizen may commit activity once.
Police may arrest once from their final position. Claims are irrevocable.
Ending early leaves unspecified choices at stay, current activity or no arrest.

A turn without `mam end` counts as a fallback even after a partial commitment.
Provider errors that surface before the deadline stop the run as incomplete. A run
whose fallbacks exceed 10% of its turns **fails**: the model cannot play the
benchmark, and the run gets no score, not even zero. The run also stops early
when its failure is certain (fallbacks above 10% of every possible turn) or
when half of its first 48 turns fall back. See
[artifacts and failures](artifacts-and-failures.md) for the retry policy and
recorded counts.
