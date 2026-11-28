"""Unperturbed toric code on a periodic square lattice."""

from dataclasses import dataclass
from functools import cached_property
from math import isfinite, sqrt
from numbers import Integral
from typing import Literal

import numpy as np
import quimb.operator as qop
import quimb.tensor as qtn
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from .models import SiteOrder

EdgeSite = tuple[int, int, Literal["h", "v"]]
StabilizerSupport = tuple[EdgeSite, EdgeSite, EdgeSite, EdgeSite]


@dataclass(frozen=True)
class ToricCodeReference:
    """Exact ground-space and excitation data from the stabilizer constraints."""

    ground_energy: float
    ground_degeneracy: int
    gap: float
    independent_stabilizers: int


@dataclass(frozen=True)
class ToricCode2D:
    """A rectangular torus with one qubit on each lattice edge.

    The Hamiltonian is ``-j_star * sum(A) - j_plaquette * sum(B)``, where
    each A is a four-Pauli-X star and each B is a four-Pauli-Z plaquette.
    Qubit labels are ``(row, col, 'h')`` and ``(row, col, 'v')`` for the
    edges pointing right and down, respectively, from the given vertex.
    Both coordinates wrap around. The couplings are positive.
    """

    rows: int
    cols: int
    j_star: float = 1.0
    j_plaquette: float = 1.0

    def __post_init__(self) -> None:
        for dimension in (self.rows, self.cols):
            if (
                isinstance(dimension, bool)
                or not isinstance(dimension, Integral)
                or dimension < 2
            ):
                raise ValueError("toric code requires integer rows and cols of at least two")
        for coupling in (self.j_star, self.j_plaquette):
            if not isfinite(coupling) or coupling <= 0:
                raise ValueError("j_star and j_plaquette must be finite and positive")

    @property
    def n_sites(self) -> int:
        return 2 * int(self.rows) * int(self.cols)

    @cached_property
    def sites(self) -> tuple[EdgeSite, ...]:
        return tuple(
            (row, col, direction)
            for row in range(self.rows)
            for col in range(self.cols)
            for direction in ("h", "v")
        )

    @cached_property
    def stars(self) -> tuple[StabilizerSupport, ...]:
        """Edges incident to each vertex, in row-major vertex order."""
        return tuple(
            (
                (row, col, "h"),
                (row, col, "v"),
                (row, (col - 1) % self.cols, "h"),
                ((row - 1) % self.rows, col, "v"),
            )
            for row in range(self.rows)
            for col in range(self.cols)
        )

    @cached_property
    def plaquettes(self) -> tuple[StabilizerSupport, ...]:
        """Edges bounding each face, indexed by its top-left vertex."""
        return tuple(
            (
                (row, col, "h"),
                (row, (col + 1) % self.cols, "v"),
                ((row + 1) % self.rows, col, "h"),
                (row, col, "v"),
            )
            for row in range(self.rows)
            for col in range(self.cols)
        )

    def ordered_sites(self, order: SiteOrder = "snake") -> tuple[EdgeSite, ...]:
        if order == "row-major":
            return self.sites
        if order == "snake":
            return tuple(
                sorted(self.sites, key=lambda s: (s[0], -s[1] if s[0] % 2 else s[1], s[2]))
            )
        raise ValueError("order must be 'row-major' or 'snake'")

    def operator(self, order: SiteOrder = "row-major") -> qop.SparseOperatorBuilder:
        """Build the four-body Hamiltonian using Pauli matrices."""
        space = qop.HilbertSpace(sites=self.ordered_sites(order))
        builder = qop.SparseOperatorBuilder(hilbert_space=space, atol=0.0)
        for axis, supports, coupling in (
            ("x", self.stars, self.j_star),
            ("z", self.plaquettes, self.j_plaquette),
        ):
            for support in supports:
                builder.add_term(-coupling, *((axis, site) for site in support))
        return builder

    def sparse_hamiltonian(self, order: SiteOrder = "row-major") -> csr_matrix:
        """Return the full Hilbert-space Hamiltonian as a SciPy CSR matrix."""
        return self.operator(order).build_sparse_matrix(stype="csr")

    def mpo_hamiltonian(self, order: SiteOrder = "snake") -> qtn.MatrixProductOperator:
        """Return the Hamiltonian as an MPO of the ordered edge qubits."""
        return self.operator(order).build_mpo()

    def stabilizer_reference(self) -> ToricCodeReference:
        """Use the two global stabilizer relations on the torus."""
        # The product of all stars and the product of all plaquettes each
        # equal I. The two relations leave two logical qubits and force
        # violated stabilizers of each type to occur in pairs.
        return ToricCodeReference(
            ground_energy=-(self.j_star + self.j_plaquette) * (self.n_sites // 2),
            ground_degeneracy=4,
            gap=4 * min(self.j_star, self.j_plaquette),
            independent_stabilizers=self.n_sites - 2,
        )

    def stabilizer_state(
        self, *, max_sites: int = 16, order: SiteOrder = "row-major"
    ) -> NDArray[np.float64]:
        """Return a normalized dense ground state in one logical sector.

        The all-zero ket satisfies every Z plaquette. Projecting onto each
        independent X star gives an equal superposition of its star orbit.
        This state has eigenvalue +1 under each of the two logical Z loops.
        """
        if isinstance(max_sites, bool) or not isinstance(max_sites, Integral) or max_sites < 1:
            raise ValueError("max_sites must be a positive integer")
        if self.n_sites > max_sites:
            raise ValueError(f"dense stabilizer states are limited to {max_sites} sites for this run")

        site_bits = {site: 1 << i for i, site in enumerate(reversed(self.ordered_sites(order)))}
        orbit = [0]
        for support in self.stars[:-1]:
            mask = sum(site_bits[site] for site in support)
            orbit += [basis_index ^ mask for basis_index in orbit]

        state = np.zeros(1 << self.n_sites)
        state[orbit] = 1 / sqrt(len(orbit))
        return state
