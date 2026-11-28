"""Ground-state outputs shared by the simulation backends."""

from dataclasses import dataclass, field
from typing import Hashable


@dataclass(frozen=True)
class GroundStateResult:
    """Energy and backend-native state for a single ground-state run.

    ``energy_standard_error`` is in total-energy units when a sampled
    backend provides an estimate. ``site_order`` labels the native state.
    """

    method: str
    energy: float
    n_sites: int
    elapsed_seconds: float
    state: object = field(repr=False, compare=False)
    site_order: tuple[Hashable, ...]
    converged: bool | None = None
    energy_standard_error: float | None = None

    @property
    def energy_per_site(self) -> float:
        return self.energy / self.n_sites
