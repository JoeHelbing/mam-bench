"""Built-in Benchmark Simulation implementations."""


def time_mean(trace: tuple[float, ...], horizon: int) -> float:
    """Average steps 1..horizon of a trajectory (index 0 is initial state), holding final value."""
    steps = trace[1 : horizon + 1]
    return (sum(steps) + trace[-1] * (horizon - len(steps))) / horizon
