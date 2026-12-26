"""Built-in Benchmark Simulation implementations.

Every simulation runs both worlds to max_steps with no early stop, so each
trajectory holds max_steps + 1 values: index 0 is the initial state and index
t is the state after step t.
"""

from statistics import fmean


def time_mean(trace: tuple[float, ...], horizon: int) -> float:
    """Average steps 1..horizon of a full trajectory; index 0 is the initial state."""
    if len(trace) != horizon + 1:
        raise ValueError(f"trajectory has {len(trace) - 1} steps, expected {horizon}")
    return fmean(trace[1:])


def reference_prompt(metric: str, *, increase: bool, steps: int, selected: int, timing: str) -> str:
    """Describe the assigned scoring direction and the two worlds at the same moment."""
    gap = "controlled_t - reference_t" if increase else "reference_t - controlled_t"
    return f"""Score

Both worlds start with the same board. In the reference world, the {selected}
selected agents follow the ordinary policy. In the controlled world,
your team chooses their actions.

Score = 100 * mean over t = 1..{steps} of ({gap}).
Each term uses {metric} at the end of step t. A favorable difference
of 0.05 held at every step earns 5 points. Scores can be negative.

Observation

current_{metric} and reference_step_{metric} compare the two worlds
{timing}. reference_final_{metric} gives the reference value after step {steps}.
Displayed metrics are rounded to three decimal places. Scoring uses the
original values.

Board and turns

Each cell holds at most one person. Coordinates are [row, column]. The
board wraps at its edges. The row and column labels on rendered_map are
absolute coordinates. @ marks you and . marks an empty cell. The lists
of other agents exclude you."""


def reference_view(
    metric: str,
    step: int,
    current: float,
    reference: tuple[float, ...] | None,
    completed: int,
) -> dict[str, object]:
    """Shared observation fields: the step being decided and the outcome metric.

    `completed` counts the finished steps that `current` reflects. The reference
    is read at that same index, so the two values always describe one moment.
    Before the reference world has run, its fields are None.
    """
    return {
        "step": step,
        f"current_{metric}": round(current, 3),
        f"reference_step_{metric}": round(reference[completed], 3) if reference else None,
        f"reference_final_{metric}": round(reference[-1], 3) if reference else None,
    }


def visible_axis(center: int, radius: int, size: int) -> list[int]:
    """Keep wrapped cells in display order, showing each coordinate at most once."""
    start = center - min(radius, size // 2)
    return [(start + i) % size for i in range(min(2 * radius + 1, size))]


def render_map(
    center: tuple[int, int], radius: int, size: int, symbols: dict[tuple[int, int], str]
) -> list[str]:
    """Label a local map with absolute coordinates. Unoccupied cells are dots."""
    rows = visible_axis(center[0], radius, size)
    columns = visible_axis(center[1], radius, size)
    width = max(6, 1 + max(map(len, symbols.values()), default=0))
    header = "    " + "".join(f"{'c' + str(c):>{width}}" for c in columns)
    lines = [header]
    for r in rows:
        cells = ["@" if (r, c) == center else symbols.get((r, c), ".") for c in columns]
        lines.append(f"r{r:<3}" + "".join(f"{cell:>{width}}" for cell in cells))
    return lines
