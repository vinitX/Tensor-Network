# Heisenberg scaling benchmarks

The runs use open lattices with J₁ = 1, J₂ = 0.5, and seed 0. The host is a Windows laptop with an Intel Core i9-13900HX, 32 GiB RAM, and a GeForce RTX 4080 Laptop GPU with 12,282 MiB VRAM. CPU workers use one BLAS thread. CUDA workers use PyTorch 2.8.0 with CUDA 12.8. The main CPU and CUDA comparisons use float64.

Each case runs in a fresh process. `solver_seconds` includes state preparation and the reported energy. `order_seconds` measures squared Néel order separately. `wall_seconds` includes process startup and both stages. The driver samples process-tree RSS and records peak PyTorch allocated memory for CUDA. The default wall-time limit is 300 s per case. The RSS and CUDA allocation caps are each 4,096 MiB.

The CSV energy and order error columns use a completed ED reference for the same lattice. The size sweep holds each method's solver budget fixed. Order measurements default to lattices of at most 16 sites. Cases that stop during order measurement retain their solver results.

## Largest tested sizes

These are the largest lattices that returned energies on the measured ladders. MPS size runs use M = 16 with a six-sweep cap. PEPS size runs use D = 2 and four sweeps per time step unless stated otherwise. Times are single-run solver measurements. The initial sweep used a 30 s worker deadline and a 4 GiB RSS cap. [CPU sweep](cpu.csv) · [Extended sizes and bond dimensions](large.csv) · [CUDA sweep](cuda.csv) · [Longer-deadline CUDA runs](cuda-extended.csv)

| Method | Largest lattice with energy | Solver time (s) | Sweep outcome |
| --- | ---: | ---: | --- |
| Sparse ED | 4×4 | 0.53 | 4×5 reached the RSS limit |
| Quimb DMRG | 24×24 | 154.22 | 32×32 reached the five-minute deadline |
| TeNPy DMRG | 16×16 | 80.37 | 16×16 completed in the five-minute sweep |
| Quimb Simple Update, CPU | 32×32 | 79.65 | Largest size tested in the five-minute sweep |
| Quimb Simple Update, CUDA | 24×24 | 220.21 | 32×32 reached the five-minute deadline |
| Quimb Full Update | 6×6 | 199.15 | Largest size tested in the five-minute sweep |
| YASTN NTU, CPU | 6×6 | 63.88 | Largest size tested in the five-minute sweep |
| YASTN NTU, CUDA | 3×3 | 273.48 | Returned energy. The Néel-order measurement reached the five-minute deadline. |
| NetKet sampled | 10×10 | 33.87 | Ladder endpoint at 40 updates and 512 samples |

![Solver time and energy per spin versus lattice size](scaling.png)

The overview plots measured energies and solver times from the fixed-budget CPU size sweeps. The legend gives the MPS and PEPS bond caps and the hidden-layer width and sample count for NetKet's RBM. Sparse ED supplies exact energies at the sizes it reached. [Five-minute size sweep](size-300s.csv) · [Five-minute PEPS sweep](peps-300s.csv)

## Accuracy and solver budgets

The [CPU sweep](cpu.csv) varies one parameter at a time within each listed comparison. The table shows absolute deviations from ED on the same lattice. The MPS runs use six sweeps and the PEPS runs use four sweeps per time step.

| Method and lattice | Budget | Solver time (s) | Energy error per site | Néel m² error |
| --- | ---: | ---: | ---: | ---: |
| Quimb DMRG, 4×4 | M = 4 | 0.37 | 0.03472 | 0.02851 |
| Quimb DMRG, 4×4 | M = 16 | 0.54 | 0.003344 | 0.005746 |
| Quimb DMRG, 4×4 | M = 64 | 1.29 | 0.0000593 | 0.000128 |
| TeNPy DMRG, 4×4 | M = 64 | 1.99 | 0.0000589 | 0.000144 |
| Quimb Full Update, 3×2 | D = 2 | 2.03 | 0.04224 | 0.01687 |
| Quimb Full Update, 3×2 | D = 4 | 1.75 | 0.02104 | 0.01174 |

On 6×6, Quimb reached M = 64 in 11.94 s and TeNPy reached M = 128 in 11.14 s. Their energies per site were −0.476179 and −0.478317, with Néel m² of 0.09058 and 0.09302. These are measurements of the prepared states. TeNPy uses `max_trunc_err=1.0` in the sweep to retain low-rank approximations. [Extended bond-dimension sweep](large.csv)

The 3×4 Simple Update sweep illustrates the effect of optimization budget. At D = 4, increasing from four to sixteen sweeps per time step lowered energy error per site from 0.1970 to 0.00524 and Néel m² error from 0.0909 to 0.0114. Solver time rose from 0.80 s to 1.96 s. D = 8 returned an energy in 20.04 s, and the order measurement hit the case timeout. On 6×6, the D = 3 order measurement hit the RSS budget after the solver returned energy. The D = 1 recheck in `large.csv` uses the exact product-state moments. [PEPS refinement sweep](peps-refinement.csv)

## Full Update after Simple Update

The warm start runs sixteen Simple Update sweeps at each of τ = 0.3, 0.1, 0.03, and 0.01. The matched refinement control starts from the same prepared state and runs two more sweeps at each of τ = 0.1, 0.03, and 0.01 using either Simple or Full Update. The cold Full Update baseline runs four sweeps at each of the original four time steps from the seeded random PEPS. All PEPS errors below use exact dense contractions of the final states against ED. Solver time includes state preparation and the boundary-MPS energy evaluation. [Warm-start benchmark data](peps-warm-start.csv)

| 3×4 method | Bond cap | Solver time (s) | Energy error per spin | Néel m² error |
| --- | ---: | ---: | ---: | ---: |
| Cold Full Update | D = 2 | 11.67 | 0.13650 | 0.08987 |
| Simple Update | D = 2 | 1.42 | 0.03186 | 0.01640 |
| Simple → Full Update | D = 2 | 5.39 | 0.03132 | 0.01730 |
| Cold Full Update | D = 4 | 156.16 | 0.05422 | 0.04497 |
| Simple Update | D = 4 | 1.88 | 0.00524 | 0.01141 |
| Simple → Simple Update | D = 4 | 2.09 | 0.00501 | 0.01164 |
| Simple → Full Update | D = 4 | 52.49 | 0.00333 | 0.00755 |
| Quimb DMRG | M = 16 | 0.40 | 0.00163 | 0.00291 |

On 3×2, Simple → Full Update at D = 6 reduced the energy error from 0.00124 to 0.00102 per spin and the Néel m² error from 0.00742 to 0.00535 relative to the Simple Update checkpoint. On 3×4, a single D = 6 Full Update sweep with four local fit iterations per gate reached the five-minute limit.

On 3×4, preparing the state at D = 4 and growing it to D = 6 with six more Simple Update sweeps gave an energy error of 0.00367 per spin. One extra Simple Update sweep at τ = 0.03 reduced it to 0.00355. The corresponding Full Update with one local fit iteration reached the deadline for the combined 300 s trial, which also included the two control measurements.

The 3×4 MPS reaches the ED energy at M = 64. These narrow finite lattices make DMRG an accuracy reference for the PEPS optimization. The relative cost at larger widths depends on how the bond caps and solver budgets grow. [Corboz's PEPS optimization study](https://doi.org/10.1103/PhysRevB.94.035133)

```sh
spin-benchmark --rows 3 --cols 4 --j2 0.5 --methods exact peps peps-simple-full --peps-bond-dim 4 --peps-steps-per-tau 16 --peps-full-steps-per-tau 2 --magnetic-order
```

## NetKet initialization and sampling accuracy

The Marshall initialization adds a checkerboard phase to the RBM's trainable visible biases. Training uses the physical J₁–J₂ Hamiltonian. All runs below used 40 sampled updates and one hidden unit per spin. Exact summation over each trained state and comparison with ED gives the variational energy error per spin. The 3×4 and 4×4 values are medians across three training seeds. [Marshall phase in neural quantum states](https://doi.org/10.1103/PhysRevResearch.2.033075) · [Raw results](netket-estimation.csv)

| Lattice | Random, 512 training samples | Marshall, 512 training samples | Marshall, 2,048 training samples |
| --- | ---: | ---: | ---: |
| 3×4 | 0.10032 | 0.00500 | 0.00363 |
| 4×4 | 0.14254 | 0.00847 | 0.00606 |

To check the energy estimator, each sample count was evaluated with eight independent sets of chains on the same frozen Marshall state trained with 512 samples. The table gives RMS error per spin against the exact expectation of that state.

| Lattice | 512 final samples | 2,048 final samples | 8,192 final samples |
| --- | ---: | ---: | ---: |
| 3×4 | 0.00203 | 0.000735 | 0.000385 |
| 4×4 | 0.00100 | 0.00108 | 0.000415 |

On 4×4, NetKet's mean reported standard error per spin fell from 0.00170 at 512 final samples to 0.000467 at 8,192. Increasing the final sample count refines the estimate of the frozen state. Increasing the training sample count changes the optimized state. [NetKet sampling guide](https://netket.readthedocs.io/en/stable/user-guides/varstate.html)

```sh
spin-benchmark --rows 4 --cols 4 --j2 0.5 --methods exact netket --netket-initialization marshall --netket-iterations 40 --netket-samples 2048 --netket-measurement-samples 8192
```

## RTX 4080 measurements

![Wall time versus number of spins for Quimb Simple Update and YASTN NTU on CPU and GPU](peps-wall-time.png)

The plot uses completed FP64 runs with four sweeps per time step. Wall time includes worker startup, energy evaluation, and Néel-order measurement where scheduled. The five-minute runs use the same solver settings and memory caps as the initial sweep. [CPU data](cpu.csv) · [Extended CPU sizes](large.csv) · [CUDA data](cuda.csv) · [CUDA reruns](cuda-extended.csv) · [Five-minute PEPS sweep](peps-300s.csv)

CPU was faster at every lattice that both devices completed. At the largest matched sizes, Quimb Simple Update took 43.62 s on CPU and 224.02 s on the RTX at 24×24. YASTN NTU took 5.71 s on CPU and 153.99 s on the RTX at 3×2.

Quimb Simple Update used the same initial state, D = 2, boundary bond cap 16, and four sweeps per time step for each CPU and CUDA pair. Across all matched FP64 runs, energy per site agreed within 2 × 10⁻¹¹ and measured Néel m² within 3 × 10⁻¹¹. [CUDA sweep](cuda.csv)

| Lattice | CPU solver time (s) | CUDA solver time (s) | Peak Torch allocation (MiB) |
| --- | ---: | ---: | ---: |
| 3×2 | 0.32 | 1.15 | 14.2 |
| 4×4 | 0.75 | 5.53 | 14.4 |
| 6×6 | 1.77 | 13.50 | 15.2 |
| 8×8 | 3.33 | 24.87 | 16.7 |

For Quimb at 3×4 and D = 4, float32 reduced CUDA solver time from 4.03 s to 2.95 s and peak Torch allocation from 42.3 MiB to 25.3 MiB. Energy per site changed by 4.06 × 10⁻⁶ and Néel m² by 2.20 × 10⁻⁶. The matching CPU solver run took 0.80 s. In the shorter 2×2 YASTN run, CPU and CUDA energies per site agreed within 5 × 10⁻¹⁵, with solver times of 0.81 s and 24.99 s. [Float32 check](cuda-float32.csv) · [Short YASTN CPU/CUDA pair](yastn-small.csv)

## Reproduce

Install the package and the optional backends from the [main README](../../README.md). The Quimb Simple Update and YASTN CUDA cases use CUDA-enabled PyTorch. The sampled NetKet sweep uses CPU JAX. [PyTorch installation](https://pytorch.org/get-started/locally/) · [NetKet installation](https://netket.readthedocs.io/en/stable/install.html)

```sh
spin-scale --output cpu-repeat.csv --stage size --sizes 2x2 3x2 3x3 3x4 4x4 4x5 4x6 6x6 6x8 8x8 10x10 --timeout-seconds 300
spin-scale --output mps-repeat.csv --stage tune --methods exact mps --tune-size 4x4 --tune-values 4 8 16 32 64
spin-scale --output cuda-repeat.csv --stage size --methods peps-cuda yastn-cuda --sizes 3x2 3x4 4x4 4x5 4x6 6x6 8x8 10x10 --timeout-seconds 300
spin-scale --output large-repeat.csv --stage size --methods mps tenpy --sizes 10x10 16x16 24x24 32x32 --timeout-seconds 300
spin-scale --output peps-repeat.csv --stage tune --methods exact peps --tune-size 3x4 --tune-values 2 3 4 6 8 --peps-steps-per-tau 16 --timeout-seconds 300
spin-scale --output quimb-300s-repeat.csv --stage size --methods peps peps-cuda --sizes 16x16 24x24 32x32 --timeout-seconds 300
spin-scale --output yastn-300s-repeat.csv --stage size --methods yastn yastn-cuda --sizes 2x2 3x3 3x4 4x6 --timeout-seconds 300
```

Use `spin-scale --help` to adjust the lattice ladder, bond dimensions or other tuning values, sweeps, CPU threads, and memory and timing budgets. `--repeats` records multiple launches for each case. With Matplotlib installed, `python research/scaling/plot.py` regenerates both figures. The plots include the local `size-300s.csv`, `peps-300s.csv`, and `cuda-extended.csv` records where applicable.
