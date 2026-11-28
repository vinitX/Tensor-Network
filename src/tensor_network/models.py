"""Coordinate-labelled square-lattice spin Hamiltonians."""

from dataclasses import dataclass
from functools import cached_property
from math import isfinite
from numbers import Integral
from typing import Hashable, Literal, Protocol

import quimb.operator as qop
import quimb.tensor as qtn
from scipy.sparse import csr_matrix

Site = tuple[int, int]
SiteOrder = Literal["row-major", "snake"]


class SpinHamiltonian(Protocol):
    """Model representations required by the exact and flattened MPS solvers."""

    @property
    def n_sites(self) -> int: ...

    @property
    def sites(self) -> tuple[Hashable, ...]: ...

    def ordered_sites(self, order: SiteOrder = "snake") -> tuple[Hashable, ...]: ...

    def sparse_hamiltonian(self, order: SiteOrder = "row-major") -> csr_matrix: ...

    def mpo_hamiltonian(self, order: SiteOrder = "snake") -> qtn.MatrixProductOperator: ...


@dataclass(frozen=True)
class Heisenberg2D:
    """Spin-1/2 J1-J2 Heisenberg exchange on an open rectangular lattice.

    J1 couples nearest neighbours and J2 couples both diagonals of each
    plaquette. Positive couplings are antiferromagnetic. Sites are zero-based
    (row, column) coordinates.
    """

    rows: int
    cols: int
    j1: float = 1.0
    j2: float = 0.0

    def __post_init__(self) -> None:
        for dimension in (self.rows, self.cols):
            if (
                isinstance(dimension, bool)
                or not isinstance(dimension, Integral)
                or dimension < 1
            ):
                raise ValueError("rows and cols must be positive integers")
        if not all(isfinite(coupling) for coupling in (self.j1, self.j2)):
            raise ValueError("j1 and j2 must be finite")
        has_nearest = self.n_sites > 1 and self.j1 != 0
        has_diagonals = min(self.rows, self.cols) > 1 and self.j2 != 0
        if not (has_nearest or has_diagonals):
            raise ValueError("the lattice must have at least one nonzero exchange bond")

    @property
    def n_sites(self) -> int:
        return self.rows * self.cols

    @cached_property
    def sites(self) -> tuple[Site, ...]:
        return tuple((row, col) for row in range(self.rows) for col in range(self.cols))

    @cached_property
    def bonds(self) -> tuple[tuple[Site, Site, float], ...]:
        offsets = ((0, 1, self.j1), (1, 0, self.j1), (1, 1, self.j2), (1, -1, self.j2))
        return tuple(
            ((row, col), (row + dr, col + dc), coupling)
            for row, col in self.sites
            for dr, dc, coupling in offsets
            if coupling != 0 and row + dr < self.rows and 0 <= col + dc < self.cols
        )

    def ordered_sites(self, order: SiteOrder = "snake") -> tuple[Site, ...]:
        if order == "row-major":
            return self.sites
        if order == "snake":
            return tuple(sorted(self.sites, key=lambda s: (s[0], -s[1] if s[0] % 2 else s[1])))
        raise ValueError("order must be 'row-major' or 'snake'")

    def operator(self, order: SiteOrder = "row-major") -> qop.SparseOperatorBuilder:
        """Build the common operator with S = Pauli / 2 on each site."""
        space = qop.HilbertSpace(sites=self.ordered_sites(order))
        builder = qop.SparseOperatorBuilder(hilbert_space=space, atol=0.0)
        for a, b, coupling in self.bonds:
            # Use the real spin-flip representation of SxSx + SySy.
            builder.add_term(coupling / 2, ("+", a), ("-", b))
            builder.add_term(coupling / 2, ("-", a), ("+", b))
            builder.add_term(coupling / 4, ("z", a), ("z", b))
        return builder

    def sparse_hamiltonian(self, order: SiteOrder = "row-major") -> csr_matrix:
        """Return the full Hilbert-space Hamiltonian as a SciPy CSR matrix."""
        return self.operator(order).build_sparse_matrix(stype="csr")

    def mpo_hamiltonian(self, order: SiteOrder = "snake") -> qtn.MatrixProductOperator:
        """Return a Quimb MPO retaining every exchange under flattening."""
        return self.operator(order).build_mpo()

    def peps_hamiltonian(self) -> qtn.LocalHam2D:
        """Return the same exchanges as Quimb coordinate-keyed local gates."""
        terms = self.operator().build_local_terms()
        return qtn.LocalHam2D(self.rows, self.cols, H2=terms)
