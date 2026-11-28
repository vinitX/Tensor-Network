# Quantum-Hubbard research notebooks

These research notebooks come from Quantum-Hubbard commit `a30250c3a55d1cc25ab29d0a3c9431bc67568ffc`. The full upstream snapshot includes the older spin DMRG and Hubbard diagonalization notebooks. [Upstream snapshot](https://github.com/vinitX/Quantum-Hubbard/tree/a30250c3a55d1cc25ab29d0a3c9431bc67568ffc)

Quimb and TeNPy cover spin DMRG. The [Hubbard example](../../examples/hubbard_exact.py) covers open chains and rectangles in fixed spin sectors, including per-site densities and double occupancy.

| Notebook | Research experiment |
| --- | --- |
| [DMRG_Hubbard.ipynb](DMRG_Hubbard.ipynb) | Fermionic DMRG for a Hubbard chain |
| [Hubbard_BCS.ipynb](Hubbard_BCS.ipynb) | Attractive-Hubbard BCS calculations and circuit state preparation |
| [Hubbard_Lanczos_Low_Occupation.ipynb](Hubbard_Lanczos_Low_Occupation.ipynb) | Filling, interaction, and staggered-order sweeps |
| [QAOA_Hubbard.ipynb](QAOA_Hubbard.ipynb) | Cirq variational circuits with an onsite-interaction objective |

The notebooks retain their saved Colab outputs and historical dependencies. A maintained Hubbard workflow for fermionic MPS and PEPS, full-Hamiltonian circuit benchmarks, pairing correlations, periodic lattices, excited spectra, and automated filling or spin-sector sweeps remains open.

The upstream notebooks have unspecified project-wide licensing. `DMRG_Hubbard.ipynb` incorporates code from the Simple DMRG tutorial by James R. Garrison and Ryan V. Mishmash. [Simple DMRG tutorial](https://github.com/simple-dmrg/simple-dmrg) · [MIT notice](LICENSE-simple-dmrg)
