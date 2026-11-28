# Tensor-Network

A Python package for benchmarking tensor-network methods on 2D quantum spin models. It supports open spin-½ J₁–J₂ Heisenberg lattices and the periodic toric code, with exact diagonalization as a small-system reference.

## Highlights

- **Heisenberg benchmarks.** On the frustrated 3×2 lattice at J₂/J₁ = 0.5, Quimb and TeNPy DMRG matched the exact energy of −0.446314 per site. NetKet and Qiskit came within 6.3 × 10⁻⁵ per site. Qiskit reached its iteration limit.
- **PEPS optimization.** On the same lattice at bond dimension 2 and four sweeps per time step, Simple Update gave an exactly contracted energy of −0.394614 per site in 0.24 s. Full Update gave −0.404073 in 2.55 s.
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
```

The Hubbard example computes a fixed-particle-sector ground state on an open rectangle. Run tests with `python -m unittest discover -s tests`.

[Quantum-Hubbard research notebooks](research/quantum-hubbard/README.md) · [Detectability-lemma notebooks](research/DL/)
