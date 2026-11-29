# Tensor-Network

A Python package for benchmarking tensor-network methods on 2D quantum spin models. It supports open spin-½ J₁–J₂ Heisenberg lattices and the periodic toric code, with exact diagonalization as a small-system reference.

## Heisenberg benchmark

Open 3×2 lattice with J₁ = 1, J₂ = 0.5, and seed 0. All PEPS runs used bond dimension 2, boundary cap 16, and four sweeps per time step. Quimb's two PEPS runs start from the same random state. YASTN starts from a perturbed Néel product and applies forward and reverse half-step passes.

| Method | Theoretical cost of a main step | Median wall time (s) | Energy/site | ΔEnergy/site vs ED | Néel m²(π,π) |
| --- | --- | ---: | ---: | ---: | ---: |
| Exact diagonalization (ED) | `O(N·2ᴺ)` per sparse Lanczos matvec | 0.018 | −0.446314376 | 0 | 0.378555 |
| Quimb MPS/DMRG | `O(N(WM³ + W²M²))` per iterative sweep | 0.268 | −0.446314376 | 0 | 0.378555 |
| TeNPy MPS/DMRG | Same dense sweep bound, with U(1) block sparsity | 0.173 | −0.446314376 | 0 | 0.378555 |
| Quimb PEPS Simple Update | `O(D⁵)` per nearest-neighbor gate | 0.192 | −0.394614397 | +5.17 × 10⁻² | 0.346219 |
| Quimb PEPS Full Update | `O(D¹²)` per dense interior-site least-squares solve, plus a boundary environment rebuild per gate | 2.126 | −0.404072999 | +4.22 × 10⁻² | 0.361688 |
| YASTN PEPS Neighborhood Update | `O(D⁸)` for the nearest-neighbor environment contraction, plus the local fit | 4.200 | −0.406155079 | +4.02 × 10⁻² | 0.370487 |
| NetKet full-sum RBM | `O(BP)` per stochastic-reconfiguration metric matvec | 2.686 | −0.446273725 | +4.07 × 10⁻⁵ | 0.378418 |
| Qiskit statevector VQE | `O((G + K)·2ᴺ)` per energy evaluation | 4.084 | −0.446251444 | +6.29 × 10⁻⁵ | 0.379493 |

Wall times are medians of three consecutive Windows Python launches on an Intel Core i9-13900HX with one BLAS thread. The solver timers include energy evaluation and any compilation during the solve. They exclude the separate order-parameter measurement. A later rerun reproduced the accuracy columns and took 18.1 s for Full Update. Qiskit reached its 100-iteration limit.

`N` counts sites, and `M`, `W`, and `D` are the MPS, MPO, and PEPS bond dimensions. NetKet sums over `B = binom(N, floor(N/2))` spin configurations with `P` RBM parameters. `G` counts circuit gates and `K` counts Pauli terms. The costs describe kernels at fixed local spin dimension and fixed Krylov effort per DMRG update. Sweep counts, diagonal PEPS gates, boundary contractions, and optimizer iterations affect total work. [Lanczos](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.eigsh.html#notes) · [DMRG](https://arxiv.org/html/2204.05693#S2.SS3) · [Simple and Neighborhood Updates](https://arxiv.org/html/2107.06635#S6) · [Full Update](https://quimb.readthedocs.io/en/latest/autoapi/quimb/tensor/tn2d/tebd/index.html#quimb.tensor.tn2d.tebd.FullUpdate) · [NetKet SR](https://netket.readthedocs.io/en/stable/user-guides/sr.html) · [Qiskit statevector](https://github.com/Qiskit/qiskit/blob/main/qiskit/quantum_info/states/statevector.py)

## Other highlights

- **Scaling and CUDA.** Size and solver-budget sweeps cover MPS, PEPS, and sampled neural states. Quimb Simple Update and YASTN NTU also run on CUDA. [Scaling results, plots, and raw data](research/scaling/README.md)
- **PEPS warm start.** At 3×4 and D = 4, Full Update after Simple Update reduced the energy error from 0.00524 to 0.00333 per spin. [Warm-start benchmark](research/scaling/README.md#full-update-after-simple-update)
- **PEPS contraction.** On a fixed 4×4 PEPS, Quimb and YASTN boundary MPS matched exact contraction at boundary bond dimension 16. That state's energy was 0.0801 per site above the ground energy. Belief propagation converged with a contraction error of 0.00933 per site. Expanding the local cluster reduced it to 0.00397.
- **Toric code.** Exact diagonalization and flattened MPS matched the stabilizer ground energies on both the 2×2 and 2×3 tori. The stabilizer reference gives fourfold ground-state degeneracy.

## Quick start

Use Python 3.11 or newer.

```sh
python -m pip install -e .
spin-benchmark --rows 3 --cols 2 --j2 0.5 --methods exact peps peps-full --peps-steps-per-tau 4 --peps-contractions exact boundary-mps bp
spin-benchmark --model toric-code
python examples/hubbard_exact.py
```

Use `--magnetic-order` to measure Néel and stripe correlations and `spin-benchmark --help` for solver and contraction options.

Optional backends add TeNPy DMRG, NetKet neural quantum states, Qiskit variational circuits, and YASTN finite PEPS and boundary-MPS contraction.

```sh
python -m pip install -e '.[tenpy,netket,qiskit]'
python -m pip install 'yastn @ git+https://github.com/yastn/yastn.git@f006becc09fc76baeed4dee2536e349b73a2ca97'
spin-benchmark --rows 3 --cols 2 --j2 0.5 --methods exact mps tenpy peps peps-full yastn netket qiskit --peps-steps-per-tau 4 --yastn-steps-per-tau 4 --magnetic-order
```

The Hubbard example computes a fixed-particle-sector ground state on an open rectangle. Run tests with `python -m unittest discover -s tests`.

[Quantum-Hubbard research notebooks](research/quantum-hubbard/README.md) · [Detectability-lemma notebooks](research/DL/)
