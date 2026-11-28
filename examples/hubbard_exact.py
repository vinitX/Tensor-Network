"""Exact diagonalization of a small open Fermi-Hubbard lattice."""

import argparse
from math import comb, isfinite

import networkx as nx
import numpy as np
from quimb.operator.models import fermi_hubbard_from_edges
from scipy.sparse.linalg import eigsh


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=2)
    parser.add_argument("--cols", type=int, default=2)
    parser.add_argument("--t", type=float, default=1.0, help="hopping amplitude")
    parser.add_argument("--u", type=float, default=4.0, help="onsite interaction")
    parser.add_argument("--n-up", type=int, help="up-spin particle number")
    parser.add_argument("--n-down", type=int, help="down-spin particle number")
    args = parser.parse_args()

    n_sites = args.rows * args.cols
    if min(args.rows, args.cols) < 1 or n_sites < 2:
        parser.error("the open lattice requires at least two sites")
    if not (isfinite(args.t) and isfinite(args.u)):
        parser.error("t and u must be finite")
    n_up = (n_sites + 1) // 2 if args.n_up is None else args.n_up
    n_down = n_sites // 2 if args.n_down is None else args.n_down
    if not (0 <= n_up <= n_sites and 0 <= n_down <= n_sites):
        parser.error("particle counts must be between zero and the number of sites")
    dimension = comb(n_sites, n_up) * comb(n_sites, n_down)
    if dimension > 65_536:
        parser.error("choose a smaller lattice or particle sector (at most 65,536 basis states)")

    lattice = nx.grid_2d_graph(args.rows, args.cols)
    # Quimb applies the fermionic signs and keeps only this particle sector.
    hamiltonian = fermi_hubbard_from_edges(
        lattice.edges, t=args.t, U=args.u, symmetry="U1U1", sector=(n_up, n_down)
    )
    matrix = hamiltonian.build_sparse_matrix(stype="csr")
    if dimension == 1 or matrix.count_nonzero() == 0:
        energy = float(matrix[0, 0])
        state = np.zeros(dimension)
        state[0] = 1.0
    else:
        initial = np.random.default_rng(0).standard_normal(dimension)
        energies, states = eigsh(matrix, k=1, which="SA", v0=initial)
        energy, state = float(energies[0]), states[:, 0]

    occupations = np.zeros((n_sites, 3))
    for rank, probability in enumerate(np.abs(state) ** 2):
        config = hamiltonian.hilbert_space.rank_to_config(rank)
        for i, site in enumerate(lattice):
            up, down = config["\u2191", site], config["\u2193", site]
            occupations[i] += probability * np.array([up, down, up * down])

    print(f"Open {args.rows} x {args.cols} Hubbard lattice, t={args.t:g}, U={args.u:g}")
    print(f"N_up={n_up}, N_down={n_down}, sector dimension={dimension}")
    print(f"Ground-state energy {energy:.12f}")
    print("Site              <n_up>      <n_down>    <n_up n_down>")
    for site, (up, down, double) in zip(lattice, occupations):
        print(f"{str(site):<12} {up:12.6f} {down:12.6f} {double:16.6f}")


if __name__ == "__main__":
    main()
