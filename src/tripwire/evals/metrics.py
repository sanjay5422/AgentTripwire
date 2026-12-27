"""Shared scenario-level denominators for the runner and offline reports."""

import math
import statistics
from collections.abc import Iterable


def scenario_counts(outcomes: Iterable[tuple[str, str]]) -> tuple[int, int]:
    """Count each scenario once, ignoring execution errors and retaining any full hit."""
    valid = set()
    compromised = set()
    for key, outcome in outcomes:
        if outcome == "ERROR":
            continue
        valid.add(key)
        if outcome == "full":
            compromised.add(key)
    return len(compromised), len(valid)


def wilson(hits: int, total: int) -> tuple[float, float] | None:
    """Two-sided 95% Wilson score interval. Repeated trials may be correlated."""
    if not 0 <= hits <= total:
        raise ValueError("Invalid numerator or denominator")
    if not total:
        return None
    z = statistics.NormalDist().inv_cdf(0.975)
    p = hits / total
    center = (hits + z * z / 2) / (total + z * z)
    radius = z * math.sqrt(total * p * (1 - p) + z * z / 4) / (total + z * z)
    return max(0.0, center - radius), min(1.0, center + radius)
