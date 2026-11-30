# Tensor-Network

A Python package for benchmarking tensor-network methods on 2D quantum spin models. It supports open spin-½ J₁–J₂ Heisenberg lattices and the periodic toric code, with exact diagonalization as a small-system reference.

## Heisenberg scaling

These CPU benchmarks use open lattices with J₁ = 1 and J₂ = 0.5. Seed 0 is the default, and the 4×6 Simple → Full energy uses a screened seed. The plots extend through 256 spins. The table gives the largest lattice that returned an energy for each method and the settings used for that run.

![Estimated CPU update time versus lattice size](research/scaling/scaling-runtime.png)

![Energy per spin versus lattice size](research/scaling/scaling-energy.png)

| Method | Theoretical cost of a main step | Largest lattice | Solver settings |
| --- | --- | ---: | --- |
| Sparse exact diagonalization | `O(N·2ᴺ)` per sparse Lanczos matvec | 4×4 | Lanczos runs to convergence for one lowest eigenpair in the full spin basis |
| Quimb MPS/DMRG | `O(N(WM³ + W²M²))` per sweep | 24×24 | M = 16, six-sweep cap, snake ordering |
| TeNPy MPS/DMRG | Same dense sweep bound with U(1) block sparsity | 16×16 | M = 16, six-sweep cap, snake ordering, `max_trunc_err=1.0` |
| Quimb PEPS Simple Update | `O(D⁵)` per nearest-neighbor gate | 32×32 | D = 2, χ = 16, 16 sweeps total |
| Quimb PEPS Full Update (cold start) | `O(D¹²)` per dense interior-site least-squares solve, plus environment construction | 6×6 | D = 2, χ = 16, environment cap 16, 16 sweeps total, up to four fit iterations per gate |
| Quimb PEPS Simple → Full Update | Simple Update cost for preparation plus Full Update cost for refinement | 10×10 | D = 2, χ = 16, environment cap 16, 64 SU sweeps followed by two FU sweeps at τ = 0.1 and 0.03, one fit iteration per gate, grouped environment refresh |
| YASTN PEPS Neighborhood Update | `O(D⁸)` per nearest-neighbor environment contraction, plus the local fit | 6×6 | D = 2, χ = 16, 16 sweeps total, each with forward and reverse half-step passes |
| NetKet sampled RBM | `O(SP)` per stochastic-reconfiguration metric matvec, plus sampling and local-energy evaluations | 10×10 | Marshall initialization, 100 hidden nodes, 512 samples per update, 40 updates in the size sweep and 200 in the continuation |

D = 2 Simple Update, cold-start Full Update, and YASTN use a 16-sweep budget. D = 4 Simple Update uses 128 sweeps. The dashed Simple → Full curves use 64 SU sweeps, followed by two FU sweeps for timing and up to 36 for energy. Runtime estimates multiply median step duration by the step count for each phase. YASTN estimates 16 sweeps from four measured sweeps on a single logical CPU. [Sweep counts by lattice](research/scaling/README.md#warm-start-sweep-counts) · [Benchmark data and setup](research/scaling/README.md)

`N` is the spin count, `M`, `W`, and `D` are the MPS, MPO, and PEPS bond dimensions, and `χ` is the boundary contraction cap. `S` is the sample count and `P` is the number of RBM parameters. The DMRG bound assumes fixed Krylov work per update. [Lanczos](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.eigsh.html#notes) · [DMRG](https://arxiv.org/html/2204.05693#S2.SS3) · [Simple and Neighborhood Updates](https://arxiv.org/html/2107.06635#S6) · [Full Update](https://quimb.readthedocs.io/en/latest/autoapi/quimb/tensor/tn2d/tebd/index.html#quimb.tensor.tn2d.tebd.FullUpdate) · [NetKet SR](https://netket.readthedocs.io/en/stable/user-guides/sr.html)

## Other highlights

- **Scaling and CUDA.** Quimb Simple Update, Full Update, and YASTN NTU support CUDA. A warm-start CUDA run prepares the state with SU on CPU, then runs FU on the GPU. [Scaling results, plots, and raw data](research/scaling/README.md)
- **PEPS warm start.** At 3×4 and D = 4, 18 Full Update sweeps reduced the energy error from 0.00524 to 0.00249 per spin for the best tested seed. [Warm-start benchmark](research/scaling/README.md#energy-based-handoff-and-refinement)
- **NetKet continuation.** The energy curve uses 200-update results at 6×6, 6×8, 8×8, and 10×10. On 10×10 the independently sampled energy fell from −0.38259 at 40 updates to −0.44610 per spin. [Continuation results](research/scaling/README.md#netket-continuation)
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
