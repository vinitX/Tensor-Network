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

The overview plots energies and solver times from the CPU size sweeps. Where multiple runs used the same lattice and solver settings, the plot shows their median energy and runtime. D = 2 Simple Update, cold-start Full Update, and YASTN each ran 16 sweeps, four at each of τ = 0.3, 0.1, 0.03, and 0.01. The D = 4 Simple Update series uses 128 sweeps, 32 at each of those time steps. Each cold FU gate allowed up to four local fit iterations. Both DMRG solvers had a six-sweep cap, while NetKet ran 40 optimizer updates from Marshall initialization. Sparse ED solves for one lowest eigenpair and stops on convergence. [Five-minute size sweep](size-300s.csv) · [Five-minute PEPS sweep](peps-300s.csv) · [D = 4 Simple Update sweep](peps-su-cpu-d4-128-sweeps.csv) · [Marshall scaling sweep](netket-marshall-scaling.csv)

The dashed Simple → Full curve shows 13 shapes at D = 2 from 2×2 through 10×10. Solver time includes the 64-sweep SU warm-up, the measured FU sweeps, and the energy evaluation. Nine new runs used two FU sweeps at τ = 0.1 and 0.03, grouped environment refresh, and one local fit iteration per gate. The earlier 3×4, 6×6, 8×8, and 10×10 points used six, three, one, and two FU sweeps, respectively. The 8×8 and 10×10 points use measured checkpoints from trials that reached the deadline while attempting further sweeps. [New size sweep](peps-simple-full-cpu-sizes.csv) · [Warm-start data](peps-warm-start.csv) · [Larger-lattice results](#larger-lattices)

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

### Simple Update convergence by bond dimension

A D = 4 PEPS can represent any D = 2 state by padding its virtual bonds with zeros. Simple Update evolves a particular initial state and truncates each gate with a local environment approximation. The 16-sweep D = 4 runs sometimes remained far from their eventual energy. Padding the same random D = 2 start to D = 4 with small noise in the new entries improved the short D = 4 run in seven of eight cases. [Finite-PEPS convergence procedure](https://arxiv.org/pdf/1405.3259#page=10) · [Quimb bond expansion](https://quimb.readthedocs.io/en/main/autoapi/quimb/tensor/tensor_core/index.html#quimb.tensor.tensor_core.TensorNetwork.expand_bond_dimension)

The table reports two-seed median energy errors per spin against ED. The PEPS states were contracted to dense vectors row by row to measure their exact energies. At 64 sweeps, D = 4 had lower energy in seven of eight matched runs, with the 3×3 seed-0 run still improving. At 128 sweeps, D = 4 had lower energy in all eight. On 3×4 at 128 sweeps, median Néel m² error was 0.01858 at D = 2 and 0.01161 at D = 4. [Exact-observable controls](peps-su-accuracy-d2-d4.csv) · [16-sweep timing data](peps-su-cpu-d4-sizes.csv)

| Lattice | D = 2, 16 sweeps | D = 4, 16 sweeps | D = 2, 128 sweeps | D = 4, 128 sweeps |
| --- | ---: | ---: | ---: | ---: |
| 3×2 | 0.06268 | 0.08744 | 0.03586 | 0.00132 |
| 3×3 | 0.15402 | 0.12810 | 0.02000 | 0.00210 |
| 3×4 | 0.12149 | 0.20202 | 0.03124 | 0.00407 |
| 4×4 | 0.15405 | 0.17940 | 0.03169 | 0.00583 |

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

### Energy-based handoff and refinement

Lubasch, Cirac and Bañuls ran finite-PEPS imaginary-time evolution until the energy settled at a fixed step size, then reduced the step and repeated. For their tests, converged SU states were useful starting points for FU. Corboz also found that direct variational optimization could reach a lower energy than converged FU at the same D, and that FU could stay in the starting phase in a frustrated iPEPS example. [Finite-PEPS convergence procedure, section V.A](https://arxiv.org/pdf/1405.3259#page=10) · [Variational iPEPS study, sections IV.A–B](https://doi.org/10.1103/PhysRevB.94.035133)

The 64-sweep schedule uses sixteen sweeps each at τ = 0.3, 0.1, 0.03, and 0.01. The adaptive schedule follows the same sequence and switches to FU once energy changes by at most 0.002 per spin across two consecutive four-sweep blocks at the same τ. A second early-handoff test uses the same stopping rule at τ = 0.3, with a hard cap of 24 SU sweeps. Each comparison starts from identical tensors for a given seed.

FU uses an environment bond cap of 16, grouped environment refresh, and up to two local fit iterations per gate. Each FU stage at τ = 0.1, 0.03, and 0.01 needs two consecutive two-sweep blocks with energy changes of at most 0.0002 per spin. A per-run FU time budget of 180 s can stop the trial earlier. Continued SU from each checkpoint replays the FU time steps as a control. The runs use one CPU thread. These tolerances and time steps are benchmark settings.

All four 3×4 trials at D = 4 reached the FU stopping criterion. The coarse SU schedule hit its 24-sweep cap for both seeds. Energies and Néel m² below come from exact contraction, with errors relative to ED. Wall time includes SU preparation, FU, and energy and order measurements through the final FU checkpoint. [Checkpoint data](peps-adaptive-handoff.csv)

| Seed | SU sweeps | FU sweeps | SU checkpoint energy error per spin | Continued SU error | SU → FU error | Final Néel m² error | Wall time (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 24 | 24 | 0.00899 | 0.00478 | 0.00282 | 0.00124 | 129.59 |
| 0 | 64 | 18 | 0.00524 | 0.00462 | 0.00249 | 0.00085 | 96.95 |
| 1 | 24 | 26 | 0.01158 | 0.00536 | 0.00352 | 0.00006 | 136.92 |
| 1 | 64 | 24 | 0.00840 | 0.00602 | 0.00345 | 0.00127 | 128.76 |

The coarse handoff needed more FU sweeps on both seeds. The 64-sweep schedule gave the lower energy for each seed, while the coarse handoff gave seed 1 a lower order-parameter error. The final energy gap between seeds exceeded the difference between SU schedules on either seed. Both seeds continued improving past the first few FU sweeps.

On 6×6 at D = 2, the adaptive schedule switched after 40 SU sweeps. The final energies below use boundary cap 32. The stopping rule used cap 16, which agreed within 0.000003 per spin at the handoff and final checkpoints. [6×6 checkpoint data](peps-adaptive-6x6.csv)

| SU schedule, seed 0 | SU sweeps | FU sweeps | SU checkpoint E/N | Continued SU E/N | SU → FU E/N | Wall time (s) | FU stop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Adaptive | 40 | 50 | −0.419277 | −0.448197 | −0.448929 | 189.90 | Time budget at τ = 0.01 |
| Fixed | 64 | 50 | −0.421183 | −0.448593 | −0.449039 | 163.46 | Plateau at τ = 0.01 |

Most of the energy decrease from the SU checkpoint also came from continuing SU. FU lowered E/N by another 0.00073 with the adaptive handoff and 0.00045 with the fixed schedule. The two final FU energies differed by 0.00011 per spin. Both outcomes use a single seed on 6×6 and the benchmark's fixed D.

```sh
python research/scaling/peps_handoff.py --handoffs coarse legacy --output research/scaling/peps-adaptive-handoff.csv
python research/scaling/peps_handoff.py --rows 6 --cols 6 --bond-dim 2 --seeds 0 --output research/scaling/peps-adaptive-6x6.csv
```

### Larger lattices

Each pair starts from the same seeded Simple Update checkpoint and refines with the same time steps. The SU warm-up uses sixteen sweeps at each of four time steps, or 64 sweeps and 7.04 total imaginary time, unless noted. The FU schedule uses one sweep per time step. The schedules start at τ = 0.1 and add 0.03 and 0.01 when the selected sweep count permits. Energies on 4×4 use exact contraction of the PEPS, and larger-lattice energies use boundary-MPS contraction. Solver seconds include the warm-up, the listed Full Update sweeps, and their final energy measurement. The worker deadline covers the controls and contraction checks too. [Raw PEPS scaling data](peps-warm-scaling.csv)

| Lattice | D | Full Update settings | SU checkpoint E/N | Continued SU E/N | SU → FU E/N | Solver time (s) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 4×4 | 3 | 3 sweeps, 2 fit steps, per-term refresh | −0.439288 | −0.439844 | −0.444604 | 205.08 |
| 6×6 | 2 | 3 sweeps, 2 fit steps, per-term refresh | −0.421183 | −0.421750 | −0.423403 | 40.57 |
| 6×6 | 3 | 2 sweeps, 1 fit step, per-term refresh | −0.464131 | −0.464656 | −0.466179 | 155.59 |
| 8×8 | 2 | 1 sweep, 1 fit step, per-term refresh | −0.443498 | −0.443883 | −0.444403 | 74.10 |
| 8×8 | 3 | 1 sweep, 1 fit step, grouped refresh, 32 warm-up sweeps per time step | −0.470334 | −0.470351 | −0.471966 | 106.89 |
| 10×10 | 2 | 2 sweeps, 1 fit step, grouped refresh | −0.441951 | −0.442288 | −0.442957 | 248.91 |

The 4×4 D = 3 energy error against ED fell from 0.02981 to 0.02449 per spin. The Néel m² error fell from 0.01531 to 0.01381. The D = 4 Full Update trials reached the 4 GiB memory limit. On 6×6 at D = 3, the final energy shifted by about 0.000022 per spin when the measurement cap increased from 16 to 32, compared with a 0.00152 improvement over continued SU.

The 8×8 D = 3 case used environment cap 8 for Full Update. Increasing the measurement cap from 16 to 24 moved the final energy by 0.000036 per spin, compared with a 0.00161 improvement over continued SU. The full comparison took 397.34 s. The 8×8 D = 2 and 10×10 rows show checkpoints from trials that reached five minutes while attempting additional sweeps. The 12×12 trial reached five minutes before returning a Full Update energy.

These runs measure short refinements at fixed D. Full Update fits each imaginary-time gate back into the same PEPS bond cap using the boundary environment. On 6×6, raising D from 2 to 3 lowered the SU checkpoint energy by 0.043 per spin after the same 64 sweeps. Two further FU sweeps at D = 3 lowered it by another 0.00205. The 8×8 and 10×10 runs used one local fit iteration per gate. [Quimb Full Update](https://quimb.readthedocs.io/en/latest/autoapi/quimb/tensor/tn2d/tebd/index.html#quimb.tensor.tn2d.tebd.FullUpdate)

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

![CPU and GPU PEPS wall time versus number of spins at D = 2](peps-wall-time-d2.png)

![CPU and GPU PEPS wall time versus number of spins at D = 4](peps-wall-time-d4.png)

The two plots share a wall-time scale and use completed FP64 runs with 16 sweeps total and boundary bond cap 16. Each point is the median over runs with the same lattice, solver settings, and measurement workload. Both Full Update curves start from seeded random tensors and use environment cap 16, per-gate environment refresh, and up to four local fit iterations per gate. Wall time includes worker startup, energy evaluation, and Néel-order measurement where scheduled. [D = 2 SU and NTU data](peps-300s.csv) · [D = 4 SU and NTU data](peps-d4-wall.csv) · [GPU FU at D = 2](peps-full-cuda-d2.csv) · [GPU FU at D = 4](peps-full-cuda-d4.csv)

The CPU Full Update curve combines the original size and tuning sweeps, the fixed-budget 3×4 run, and new measurements at 2×2 and 3×3. [CPU sweep](cpu.csv) · [Extended size sweep](size-300s.csv) · [3×4 run](peps-warm-start.csv) · [New D = 2 timings](peps-full-cpu-d2.csv) · [New D = 4 timing](peps-full-cpu-d4.csv)

At D = 2, Full Update took 25.25 s on CPU and 108.16 s on the RTX at 4×4. The RTX completed 4×5 in 188.44 s and reached the five-minute deadline at 4×6 and 6×6. The three-run GPU medians at 2×2, 3×2, and 3×3 were 8.14 s, 15.13 s, and 29.98 s. At D = 4, the 3×4 run took 157.55 s on CPU and 180.39 s on the RTX. [2×2 and 3×2 repeats](peps-full-cuda-d2-small-repeats.csv) · [3×3 repeats](peps-full-cuda-d2-repeat.csv) · [4×5 run](peps-full-cuda-d2-n20.csv) · [6×6 run](peps-full-cuda-d2-n36.csv)

At D = 2, CPU was faster at every matched lattice for Simple Update and NTU. At the largest matched sizes, Quimb Simple Update took 43.62 s on CPU and 224.02 s on the RTX at 24×24. YASTN NTU took 5.71 s on CPU and 153.99 s on the RTX at 3×2.

At D = 4, Quimb Simple Update completed six CPU and RTX pairs on width-three strips through 3×16. Wall time was 10.15 s on CPU and 32.31 s on the RTX at 3×16, with 7.74 s and 26.29 s respectively in the solver. The 4×4 run hit the 4 GiB budget on both devices during the solve. YASTN NTU at 2×2 took 6.29 s on CPU and 286.45 s on the RTX. At 3×2, its CPU run took 18.47 s and its RTX run reached the five-minute deadline. No matched D = 4 case favored the GPU. [D = 4 timings](peps-d4-wall.csv)

Quimb Simple Update used the same initial state, D = 2, boundary bond cap 16, and four sweeps per time step for each CPU and CUDA pair. Across all matched FP64 runs, energy per site agreed within 2 × 10⁻¹¹ and measured Néel m² within 3 × 10⁻¹¹. [CUDA sweep](cuda.csv)

| Lattice | CPU solver time (s) | CUDA solver time (s) | Peak Torch allocation (MiB) |
| --- | ---: | ---: | ---: |
| 3×2 | 0.32 | 1.15 | 14.2 |
| 4×4 | 0.75 | 5.53 | 14.4 |
| 6×6 | 1.77 | 13.50 | 15.2 |
| 8×8 | 3.33 | 24.87 | 16.7 |

For Quimb at 3×4 and D = 4, float32 reduced CUDA solver time from 4.03 s to 2.95 s and peak Torch allocation from 42.3 MiB to 25.3 MiB. Energy per site changed by 4.06 × 10⁻⁶ and Néel m² by 2.20 × 10⁻⁶. The matching CPU solver run took 0.80 s. In the shorter 2×2 YASTN run, CPU and CUDA energies per site agreed within 5 × 10⁻¹⁵, with solver times of 0.81 s and 24.99 s. [Float32 check](cuda-float32.csv) · [Short YASTN CPU/CUDA pair](yastn-small.csv)

### Full Update on CUDA

Quimb supports CUDA tensors for the Full Update environments and local least-squares solves. Use `peps-full-cuda` for a cold start or `peps-simple-full-cuda` for CPU Simple Update followed by CUDA Full Update. In Python, use `solve_peps(model, update="simple-full", device="cuda")`. The CPU and CUDA comparisons use float64. PyTorch's CUDA least-squares driver assumes full rank, so ill-conditioned local fits can behave differently from CPU. [Quimb 2D algorithms](https://quimb.readthedocs.io/en/latest/tensor/tensor-2d.html) · [PyTorch least squares](https://docs.pytorch.org/docs/stable/generated/torch.linalg.lstsq.html)

On 3×4 at D = 4, three matched runs used 64 CPU SU sweeps and two FU sweeps at τ = 0.1 with grouped environment refresh. Energy per spin agreed within 8 × 10⁻¹³. The CPU median was 14.18 s in the solver and 16.52 s wall time. The RTX median was 15.77 s in the solver and 22.93 s wall time. The solver ranges were 13.66–14.41 s on CPU and 15.67–32.26 s on the RTX. [Matched FU timing data](peps-fu-cuda-repeat.csv)

```sh
spin-scale --output fu-cuda-repeat.csv --stage size --methods peps-simple-full peps-simple-full-cuda --sizes 3x4 --repeats 3 --peps-bond-dim 4 --peps-steps-per-tau 2 --peps-full-taus 0.1 --peps-full-environment-refresh group --peps-full-fit-steps 2 --order-max-sites 0
```

## Reproduce

Install the package and the optional backends from the [main README](../../README.md). The Quimb and YASTN CUDA cases use CUDA-enabled PyTorch. The sampled NetKet sweep uses CPU JAX. [PyTorch installation](https://pytorch.org/get-started/locally/) · [NetKet installation](https://netket.readthedocs.io/en/stable/install.html)

```sh
spin-scale --output cpu-repeat.csv --stage size --sizes 2x2 3x2 3x3 3x4 4x4 4x5 4x6 6x6 6x8 8x8 10x10 --timeout-seconds 300
spin-scale --output mps-repeat.csv --stage tune --methods exact mps --tune-size 4x4 --tune-values 4 8 16 32 64
spin-scale --output cuda-repeat.csv --stage size --methods peps-cuda yastn-cuda --sizes 3x2 3x4 4x4 4x5 4x6 6x6 8x8 10x10 --timeout-seconds 300
spin-scale --output large-repeat.csv --stage size --methods mps tenpy --sizes 10x10 16x16 24x24 32x32 --timeout-seconds 300
spin-scale --output peps-repeat.csv --stage tune --methods exact peps --tune-size 3x4 --tune-values 2 3 4 6 8 --peps-steps-per-tau 16 --timeout-seconds 300
spin-scale --output quimb-300s-repeat.csv --stage size --methods peps peps-cuda --sizes 16x16 24x24 32x32 --timeout-seconds 300
spin-scale --output yastn-300s-repeat.csv --stage size --methods yastn yastn-cuda --sizes 2x2 3x3 3x4 4x6 --timeout-seconds 300
spin-scale --output quimb-d4-repeat.csv --stage size --methods peps peps-cuda --sizes 3x2 3x4 3x6 3x8 3x12 3x16 4x4 --peps-bond-dim 4 --timeout-seconds 300
spin-scale --output yastn-d4-repeat.csv --stage size --methods yastn yastn-cuda --sizes 2x2 3x2 --peps-bond-dim 4 --timeout-seconds 300
spin-scale --output research/scaling/peps-full-cuda-d2.csv --stage size --methods peps-full-cuda --peps-bond-dim 2 --sizes 2x2 3x2 3x3 3x4 4x4 4x6 --timeout-seconds 300
spin-scale --output research/scaling/peps-full-cuda-d4.csv --stage size --methods peps-full-cuda --peps-bond-dim 4 --sizes 2x2 3x2 3x4 --timeout-seconds 300
spin-scale --output research/scaling/peps-full-cuda-d2-repeat.csv --stage size --methods peps-full-cuda --peps-bond-dim 2 --sizes 3x3 --repeats 2 --timeout-seconds 300
spin-scale --output research/scaling/peps-full-cuda-d2-small-repeats.csv --stage size --methods peps-full-cuda --peps-bond-dim 2 --sizes 2x2 3x2 --repeats 2 --timeout-seconds 300
spin-scale --output research/scaling/peps-full-cuda-d2-n20.csv --stage size --methods peps-full-cuda --peps-bond-dim 2 --sizes 4x5 --timeout-seconds 300
spin-scale --output research/scaling/peps-full-cuda-d2-n36.csv --stage size --methods peps-full-cuda --peps-bond-dim 2 --sizes 6x6 --timeout-seconds 300
spin-scale --output research/scaling/peps-full-cpu-d2.csv --stage size --methods peps-full --peps-bond-dim 2 --sizes 2x2 3x3 --timeout-seconds 300
spin-scale --output research/scaling/peps-full-cpu-d4.csv --stage size --methods peps-full --peps-bond-dim 4 --sizes 2x2 --timeout-seconds 300
spin-scale --output research/scaling/peps-su-cpu-d4-sizes.csv --stage size --methods peps --peps-bond-dim 4 --sizes 2x2 3x2 3x3 3x4 4x4 4x5 4x6 6x6 6x8 --order-max-sites 0 --memory-mib 8192 --timeout-seconds 300
spin-scale --output research/scaling/peps-su-cpu-d4-128-sweeps.csv --stage size --methods peps --peps-bond-dim 4 --peps-steps-per-tau 32 --sizes 2x2 3x2 3x3 3x4 4x4 4x5 4x6 3x6 3x8 3x12 3x16 --order-max-sites 0 --memory-mib 8192 --timeout-seconds 300
spin-scale --output research/scaling/peps-simple-full-cpu-sizes.csv --stage size --methods peps-simple-full --peps-bond-dim 2 --peps-steps-per-tau 1 --peps-full-taus 0.1 0.03 --peps-full-environment-bond-dim 16 --peps-full-fit-steps 1 --peps-full-environment-refresh group --sizes 2x2 3x2 3x3 4x4 4x5 4x6 5x6 6x8 8x10 --order-max-sites 0 --timeout-seconds 300
```

Use `spin-scale --help` to adjust the lattice ladder, bond dimensions or other tuning values, sweeps, CPU threads, and memory and timing budgets. `--repeats` records multiple launches for each case. With Matplotlib installed, `python research/scaling/plot.py` regenerates the figures and includes the local timing CSVs where available.
