# Heisenberg scaling benchmarks

The runs use open lattices with J₁ = 1, J₂ = 0.5, and seed 0. The host is a Windows laptop with an Intel Core i9-13900HX, 32 GiB RAM, and a GeForce RTX 4080 Laptop GPU with 12,282 MiB VRAM. CPU workers use one BLAS thread. CUDA workers use PyTorch 2.8.0 with CUDA 12.8. The main CPU and CUDA comparisons use float64.

Each case runs in a fresh process. `solver_seconds` includes state preparation and the reported energy. `order_seconds` measures squared Néel order separately. `wall_seconds` includes process startup and both stages. The driver samples process-tree RSS and records peak PyTorch allocated memory for CUDA. The first pass uses a 30 s case budget and a 4,096 MiB RSS limit. CUDA also has a 4,096 MiB PyTorch allocation cap.

Energy and order errors use ED only when the same lattice has a completed ED reference. The size sweep holds the solver budget fixed. A completed case has a finite reported energy, with convergence recorded when the solver supplies it. Order measurements default to lattices of at most 16 sites. Cases that stop during measurement retain their solver results.

## Largest tested sizes

These are the largest lattices that returned energies on the measured ladders. MPS size runs use M = 16 with a six-sweep cap. PEPS size runs use D = 2 and four sweeps per time step unless stated otherwise. Times are single-run solver measurements. Stops refer to the 30 s worker and 4 GiB RSS budgets. [CPU sweep](cpu.csv) · [Extended sizes and bond dimensions](large.csv) · [CUDA sweep](cuda.csv)

| Method | Largest lattice with energy | Solver time (s) | Next result |
| --- | ---: | ---: | --- |
| Sparse ED | 4×4 | 0.53 | 4×5 reached the RSS limit |
| Quimb DMRG | 16×16 | 28.81 | 16×16 returned energy before the worker timed out. 24×24 timed out during the solve. |
| TeNPy DMRG | 10×10 | 21.73 | 16×16 timed out |
| Quimb Simple Update, CPU | 16×16 | 14.91 | 24×24 timed out |
| Quimb Simple Update, CUDA | 8×8 | 24.87 | 10×10 timed out |
| Quimb Full Update | 4×4 | 23.52 | 4×5 timed out |
| YASTN NTU, CPU | 4×5 | 24.06 | 4×6 timed out |
| YASTN NTU, CUDA | 2×2, one sweep per step | 24.99 | 2×2 returned energy before measurement timed out. The primary 3×2 solve timed out. |
| NetKet full sum | 3×4 | 4.61 | 4×4 timed out |
| NetKet sampled | 8×8 | 24.38 | Ladder endpoint at 40 updates and 512 samples |
| Qiskit statevector VQE | 3×4 | 2.52 | 4×4 timed out after raising the site cap |

![Solver time versus lattice size and 4×4 DMRG energy error versus solver time](scaling.png)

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

On 6×6, Quimb reached M = 64 in 11.94 s and TeNPy reached M = 128 in 11.14 s. Their energies per site were −0.476179 and −0.478317, with Néel m² of 0.09058 and 0.09302. These are measurements of the prepared states. TeNPy uses `max_trunc_err=1.0` in the sweep to retain low-rank approximations. [Extended bond-dimension sweep](large.csv)

The 3×4 Simple Update sweep illustrates the effect of optimization budget. At D = 4, increasing from four to sixteen sweeps per time step lowered energy error per site from 0.1970 to 0.00524 and Néel m² error from 0.0909 to 0.0114. Solver time rose from 0.80 s to 1.96 s. D = 8 returned an energy in 20.04 s, and the order measurement hit the case timeout. On 6×6, the D = 3 order measurement hit the RSS budget after the solver returned energy. The D = 1 recheck in `large.csv` uses the exact product-state moments. [PEPS refinement sweep](peps-refinement.csv)

## RTX 4080 measurements

Quimb Simple Update used the same initial state, D = 2, boundary bond cap 16, and four sweeps per time step for each CPU and CUDA pair. Across all matched FP64 runs, energy per site agreed within 2 × 10⁻¹¹ and measured Néel m² within 3 × 10⁻¹¹. [CUDA sweep](cuda.csv)

| Lattice | CPU solver time (s) | CUDA solver time (s) | Peak Torch allocation (MiB) |
| --- | ---: | ---: | ---: |
| 3×2 | 0.32 | 1.15 | 14.2 |
| 4×4 | 0.75 | 5.53 | 14.4 |
| 6×6 | 1.77 | 13.50 | 15.2 |
| 8×8 | 3.33 | 24.87 | 16.7 |

For Quimb at 3×4 and D = 4, float32 reduced CUDA solver time from 4.03 s to 2.95 s and peak Torch allocation from 42.3 MiB to 25.3 MiB. Energy per site changed by 4.06 × 10⁻⁶ and Néel m² by 2.20 × 10⁻⁶. The matching CPU solver run took 0.80 s. In the shorter 2×2 YASTN run, CPU and CUDA energies per site agreed within 5 × 10⁻¹⁵, with solver times of 0.81 s and 24.99 s. [Float32 check](cuda-float32.csv) · [Short YASTN CPU/CUDA pair](yastn-small.csv)

## Reproduce

Install the package and the optional backends from the [main README](../../README.md). The CUDA cases use a CUDA-enabled PyTorch build. Native Windows supports the Quimb Simple Update and YASTN NTU paths here. Published NetKet/JAX and Qiskit Aer CUDA builds use Linux, and this host has no WSL installation. [PyTorch installation](https://pytorch.org/get-started/locally/) · [NetKet installation](https://netket.readthedocs.io/en/stable/install.html) · [Qiskit Aer GPU support](https://github.com/Qiskit/qiskit-aer#installing-gpu-support)

```sh
spin-scale --output cpu-repeat.csv --sizes 3x2 3x4 4x4 4x5 4x6 6x6 6x8 8x8 --timeout-seconds 30
spin-scale --output mps-repeat.csv --stage tune --methods exact mps --tune-size 4x4 --tune-values 4 8 16 32 64
spin-scale --output cuda-repeat.csv --methods exact peps-cuda yastn-cuda --sizes 3x2 3x4 4x4 4x5 4x6 6x6 8x8 10x10 --exact-max-sites 16 --timeout-seconds 30
spin-scale --output large-repeat.csv --methods mps tenpy peps qiskit --sizes 4x4 4x5 4x6 10x10 16x16 24x24 --tune-size 6x6 --order-max-sites 36 --qiskit-max-sites 24 --timeout-seconds 30
spin-scale --output peps-repeat.csv --stage tune --methods exact peps --tune-size 3x4 --tune-values 2 3 4 6 8 --peps-steps-per-tau 16 --timeout-seconds 30
```

Use `spin-scale --help` to adjust the lattice ladder, bond dimensions or other tuning values, sweeps, CPU threads, and memory and timing budgets. `--repeats` records multiple launches for each case. With Matplotlib installed, `python research/scaling/plot.py` regenerates the figure from the recorded CSVs.
