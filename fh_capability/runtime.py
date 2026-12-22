"""Shot scheduling across parallel copies within the time budget."""
from math import ceil

import numpy as np

from capability.config import WEEK_SECONDS


def min_copies(seconds, shots, budget=WEEK_SECONDS):
    """Fewest identical copies c such that each copy runs ceil(shots_k / c) shots of every circuit k within
    the budget. Returns None if a single shot of some circuit exceeds the budget or shots are infinite."""
    seconds = np.asarray(seconds, float)
    shots = np.asarray(shots, float)
    if not np.all(np.isfinite(shots)) or np.any(seconds > budget):
        return None

    def fits(c):
        return float(np.sum(np.ceil(shots/c)*seconds)) <= budget

    lo, hi = 1, max(1, int(shots.max()))
    if not fits(hi):
        return None
    lo = max(1, int(np.sum(shots*seconds)//budget))
    if fits(lo):
        return lo
    while hi - lo > 1:
        mid = (lo + hi)//2
        if fits(mid):
            hi = mid
        else:
            lo = mid
    return hi


def wall_seconds(seconds, shots, copies):
    return float(np.sum(np.ceil(np.asarray(shots, float)/copies)*np.asarray(seconds, float)))
