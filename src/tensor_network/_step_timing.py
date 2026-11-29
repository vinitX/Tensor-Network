"""Opt-in timing of a solver's native sweeps or updates."""

from collections.abc import Callable
from time import perf_counter


StepObserver = Callable[[str, float], None]


def time_step(step, phase: str, observer: StepObserver | None, synchronize=None):
    """Report each completed step without including its reporting overhead."""
    if observer is None:
        return step

    def timed(*args, **kwargs):
        if synchronize is not None:
            synchronize()
        start = perf_counter()
        result = step(*args, **kwargs)
        if synchronize is not None:
            synchronize()
        observer(phase, perf_counter() - start)
        return result

    return timed
