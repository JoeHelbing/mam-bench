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


def reference_prompt(metric: str) -> str:
    """Prompt text describing the fields reference_view adds to an observation."""
    return (
        f"In your observations, current_{metric} is your world's {metric}, "
        f"reference_step_{metric} is the reference world's {metric} at the same point "
        f"in the run, and reference_final_{metric} is the reference world's {metric} "
        "after max_steps."
    )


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
        f"current_{metric}": current,
        f"reference_step_{metric}": reference[completed] if reference else None,
        f"reference_final_{metric}": reference[-1] if reference else None,
    }
