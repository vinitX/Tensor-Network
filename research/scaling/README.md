# Heisenberg scaling benchmarks

The runs use open lattices with J₁ = 1, J₂ = 0.5, and seed 0. The host is a Windows laptop with an Intel Core i9-13900HX, 32 GiB RAM, and a GeForce RTX 4080 Laptop GPU with 12,282 MiB VRAM. CPU workers use one BLAS thread. CUDA workers use PyTorch 2.8.0 with CUDA 12.8. The main CPU and CUDA comparisons use float64.

Each case runs in a fresh process. `solver_seconds` includes state preparation and the reported energy. `order_seconds` measures squared Néel order separately. `wall_seconds` includes process startup and both stages. The driver samples process-tree RSS and records peak PyTorch allocated memory for CUDA. The first pass uses a 30 s case budget and a 4,096 MiB RSS limit. CUDA also has a 4,096 MiB PyTorch allocation cap.

Energy and order errors use ED only when the same lattice has a completed ED reference. The size sweep holds the solver budget fixed. A completed case has a finite reported energy, with convergence recorded when the solver supplies it. Order measurements default to lattices of at most 16 sites. Cases that stop during measurement retain their solver results.

## Accuracy and solver budgets

The [CPU sweep](cpu.csv) varies one parameter at a time within each listed comparison. The table shows absolute deviations from ED on the same lattice. The MPS runs use six sweeps, the PEPS runs use four sweeps per time step, full-sum NetKet uses 100 updates, and Qiskit has a 40-iteration optimizer cap.

| Method and lattice | Budget | Solver time (s) | Energy error per site | Néel m² error |
| --- | ---: | ---: | ---: | ---: |
| Quimb DMRG, 4×4 | M = 4 | 0.37 | 0.03472 | 0.02851 |
| Quimb DMRG, 4×4 | M = 16 | 0.54 | 0.003344 | 0.005746 |
| Quimb DMRG, 4×4 | M = 64 | 1.29 | 0.0000593 | 0.000128 |
| TeNPy DMRG, 4×4 | M = 64 | 1.99 | 0.0000589 | 0.000144 |
| Quimb Full Update, 3×2 | D = 2 | 2.03 | 0.04224 | 0.01687 |
| Quimb Full Update, 3×2 | D = 4 | 1.75 | 0.02104 | 0.01174 |
| NetKet full sum, 3×2 | 48 RBM parameters | 2.86 | 0.0000407 | 0.000137 |
| NetKet full sum, 3×2 | 174 RBM parameters | 2.73 | 0.0000190 | 0.000010 |
| Qiskit, 3×2 | 1 ansatz repetition | 0.43 | 0.06198 | 0.03817 |
| Qiskit, 3×2 | 3 ansatz repetitions | 3.77 | 0.000602 | 0.006571 |

For sampled NetKet at 3×2, increasing the sample count from 256 to 2,048 reduced the energy standard error per site from 0.00455 to 0.00193. The energy error stayed between 0.065 and 0.069 with the 40-update training budget.

## RTX 4080 measurements

Quimb Simple Update used the same initial state, D = 2, boundary bond cap 16, and four sweeps per time step for each CPU and CUDA pair. Across all matched FP64 runs, energy per site agreed within 2 × 10⁻¹¹ and measured Néel m² within 3 × 10⁻¹¹. [CUDA sweep](cuda.csv)

| Lattice | CPU solver time (s) | CUDA solver time (s) | Peak Torch allocation (MiB) |
| --- | ---: | ---: | ---: |
| 3×2 | 0.32 | 1.15 | 14.2 |
| 4×4 | 0.75 | 5.53 | 14.4 |
| 6×6 | 1.77 | 13.50 | 15.2 |
| 8×8 | 3.33 | 24.87 | 16.7 |

For Quimb at 3×4 and D = 4, float32 reduced CUDA solver time from 4.03 s to 2.95 s and peak Torch allocation from 42.3 MiB to 25.3 MiB. Energy per site changed by 4.06 × 10⁻⁶ and Néel m² by 2.20 × 10⁻⁶. The matching CPU solver run took 0.80 s. YASTN CUDA passed a small parity check, then exceeded the 30 s case budget on the primary 3×2 sweep. [Float32 check](cuda-float32.csv)

## Reproduce

Install the package and the optional backends from the [main README](../../README.md). The CUDA cases use a CUDA-enabled PyTorch build. Native Windows supports the Quimb Simple Update and YASTN NTU paths here. Published NetKet/JAX and Qiskit Aer CUDA builds use Linux, and this host has no WSL installation. [PyTorch installation](https://pytorch.org/get-started/locally/) · [NetKet installation](https://netket.readthedocs.io/en/stable/install.html) · [Qiskit Aer GPU support](https://github.com/Qiskit/qiskit-aer#installing-gpu-support)

```sh
spin-scale --output cpu-repeat.csv --sizes 3x2 3x4 4x4 4x5 4x6 6x6 6x8 8x8 --timeout-seconds 30
spin-scale --output mps-repeat.csv --stage tune --methods exact mps --tune-size 4x4 --tune-values 4 8 16 32 64
spin-scale --output cuda-repeat.csv --methods exact peps-cuda yastn-cuda --sizes 3x2 3x4 4x4 4x5 4x6 6x6 8x8 10x10 --exact-max-sites 16 --timeout-seconds 30
```

Use `spin-scale --help` to adjust the lattice ladder, bond dimensions or other tuning values, sweeps, CPU threads, and memory and timing budgets. `--repeats` records multiple launches for each case.
