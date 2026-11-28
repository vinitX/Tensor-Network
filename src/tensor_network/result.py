"""Ground-state outputs shared by the simulation backends."""

from dataclasses import dataclass, field

from .models import Site


@dataclass(frozen=True)
class GroundStateResult:
    """Energy and backend-native state for a single ground-state run."""

    method: str
    energy: float
    n_sites: int
    elapsed_seconds: float
    state: object = field(repr=False, compare=False)
    site_order: tuple[Site, ...]
    converged: bool | None = None

    @property
    def energy_per_site(self) -> float:
        return self.energy / self.n_sites
