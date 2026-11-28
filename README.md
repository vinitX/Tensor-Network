# Tensor-Network

Python tools for comparing ground-state simulations of two-dimensional quantum spin models. The first model is the spin-½ square-lattice Heisenberg model with nearest-neighbor exchange `J1` and exchange `J2` across both plaquette diagonals. The lattice is a finite rectangle with open boundaries and uses `S = Pauli / 2`.

## Run a benchmark

With Python 3.11 or newer, install from the repository root and run a small comparison.

```sh
python -m pip install -e .
spin-benchmark --rows 2 --cols 2 --magnetic-order
spin-benchmark --rows 3 --cols 2 --j2 0.5 --mps-order snake
```

The benchmark reports total and per-site energy, the signed per-site difference from exact diagonalization (ED), and solver time. The first call can include Quimb's just-in-time compilation. `--methods mps peps` omits ED when the lattice exceeds the default 16-spin ED limit. Use `--help` for the controls.

| Method | Algorithm | Main controls |
| --- | --- | --- |
| `exact` | SciPy sparse Lanczos in the full spin basis | Site limit and starting-vector seed |
| `mps` | Quimb two-site DMRG after flattening the lattice | Snake or row-major order, bond-dimension schedule, sweeps, and tolerance |
| `peps` | Quimb finite PEPS imaginary-time simple update on the 2D grid | PEPS bond dimension, time-step schedule, and boundary contraction bond dimension |

The MPS matrix product operator retains vertical and diagonal couplings after flattening. PEPS needs at least two rows and two columns. Its energy is estimated from a finite boundary contraction and can fall below ED at small contraction bond dimensions. The PEPS solver reports the result after the requested time-step schedule. [Quimb operator guide](https://quimb.readthedocs.io/en/latest/operator/operator-basics.html) · [Quimb 2D algorithms](https://quimb.readthedocs.io/en/latest/tensor/tensor-2d.html)

## Explore magnetic order

For `J1 > 0`, vary `J2 / J1` to introduce frustration. Use the squared magnetic order at `(π, π)` to track Néel correlations and at `(π, 0)` and `(0, π)` to track the two stripe orientations. The observable is `S(q) / N`, where `S(q)` is the spin-dot-spin structure factor including on-site terms.

```python
from math import pi

from tensor_network import Heisenberg2D, magnetic_order_squared, solve_mps

for j2 in (0.0, 0.5, 1.0):
    model = Heisenberg2D(4, 4, j1=1.0, j2=j2)
    result = solve_mps(model, bond_dims=(8, 16, 32, 64))
    neel = magnetic_order_squared(result)
    stripe = max(magnetic_order_squared(result, q) for q in ((pi, 0), (0, pi)))
    print(j2, result.energy_per_site, neel, stripe, result.converged)
```

`solve_exact` and `solve_peps` return the same result interface, including a backend-native state and its site order. Measuring magnetic order uses all site pairs. To use finite lattices to study phases, compare across lattice sizes and tensor-network bond dimensions, and vary PEPS contraction accuracy separately. Resolving the intermediate frustrated region also calls for observables such as dimer correlations. [Finite-cylinder J1–J2 study](https://arxiv.org/abs/1702.08197)

The open 4 × 4 sweep below uses `J1 = 1`, the MPS schedule above, and default PEPS settings (`D = 2`, boundary bond cap `16`). The magnetic columns come from ED. The stripe column is the larger of the two orientations.

| `J2 / J1` | ED energy/site | MPS energy/site | PEPS energy/site | Néel order squared | Stripe order squared |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0 | −0.574325 | −0.574295 | −0.544001 | 0.233090 | 0.033200 |
| 0.5 | −0.469097 | −0.469039 | −0.437145 | 0.180441 | 0.034050 |
| 1.0 | −0.501415 | −0.501212 | −0.434696 | 0.049699 | 0.107854 |

At `J2 / J1 = 0.5`, MPS reached the 12-sweep limit before meeting its energy-change tolerance.

## Next models and comparisons

- Compare the baseline against TeNPy for symmetry-aware MPS and YASTN or peps-torch for independent PEPS calculations. Tenax also offers a JAX-based DMRG and iPEPS path. [TeNPy](https://arxiv.org/abs/2408.02010) · [YASTN fPEPS](https://yastn.github.io/yastn/yastn.fpeps.html) · [peps-torch](https://github.com/jurajHasik/peps-torch) · [Tenax](https://tenax-lab.github.io/)
- Add NetKet neural quantum states and a small-system circuit benchmark as optional backends. NetKet's built-in Heisenberg operator uses Pauli normalization and can apply a sublattice sign transform. Qiskit's Hamiltonian variational ansatz provides a circuit benchmark for the exchange model. [NetKet Heisenberg operator](https://github.com/netket/netket/blob/main/netket/operator/_heisenberg.py) · [Qiskit ansatz](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.hamiltonian_variational_ansatz) · [TensorCircuit-NG](https://github.com/tensorcircuit/tensorcircuit-ng)
- Extend the model interface for the toric code's edge spins and four-spin star and plaquette operators. Start with a small stabilizer or ED reference before comparing tensor-network states.

The imported [Quantum-Hubbard research notebooks](research/quantum-hubbard/README.md) are available for follow-on work on fermionic models. The original Tensor-Network notebooks remain at the repository root.

Run regression checks with `python -m unittest discover -s tests`.
