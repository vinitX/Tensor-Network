"""Ground-state outputs shared by the simulation backends."""

from dataclasses import dataclass, field
from typing import Hashable


@dataclass(frozen=True)
class EnergyCheckpoint:
    """Energy per spin and the decision made at an update checkpoint."""

    phase: str
    sweeps: int
    tau: float
    imaginary_time: float
    energy_per_site: float | None
    attempt: int = 1
    decision: str | None = None


@dataclass(frozen=True)
class GroundStateResult:
    """Energy and backend-native state for a single ground-state run.

    ``energy_standard_error`` is in total-energy units when a sampled
    backend provides an estimate. ``site_order`` labels the native state.
    ``retained_sweeps`` counts the sweeps that produced the returned state
    in each monitored update phase. ``energy_checkpoints`` also records
    discarded warm-up attempts and rejected checkpoints.
    """

    method: str
    energy: float
    n_sites: int
    elapsed_seconds: float
    state: object = field(repr=False, compare=False)
    site_order: tuple[Hashable, ...]
    converged: bool | None = None
    energy_standard_error: float | None = None
    retained_sweeps: dict[str, int] | None = None
    energy_checkpoints: tuple[EnergyCheckpoint, ...] = ()

    @property
    def energy_per_site(self) -> float:
        return self.energy / self.n_sites
