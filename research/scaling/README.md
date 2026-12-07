# Heisenberg scaling benchmarks

The runs use open lattices with J₁ = 1, J₂ = 0.5, and seed 0. The host is a Windows laptop with an Intel Core i9-13900HX, 32 GiB RAM, and a GeForce RTX 4080 Laptop GPU with 12,282 MiB VRAM. CPU workers use one BLAS thread. CUDA workers use PyTorch 2.8.0 with CUDA 12.8. The main CPU and CUDA comparisons use float64.

Each case runs in a fresh process. `solver_seconds` includes state preparation and the reported energy. `order_seconds` measures squared Néel order separately. `wall_seconds` includes process startup and both stages. The driver samples process-tree RSS and records peak PyTorch allocated memory for CUDA. The default wall-time limit is 300 s per case. The RSS and CUDA allocation caps are each 4,096 MiB.

The CSV energy and order error columns use a completed ED reference for the same lattice. Order measurements default to lattices of at most 16 sites. Cases that stop during order measurement retain their solver results.

## Largest tested sizes

These are the largest lattices that returned energies on the measured ladders. MPS size runs use M = 16 with a six-sweep cap. PEPS size runs use D = 2 and four sweeps per time step unless stated otherwise. Times are single-run solver measurements. The initial sweep used a 30 s worker deadline and a 4 GiB RSS cap. [CPU sweep](data/cpu.csv) · [Extended sizes and bond dimensions](data/large.csv) · [CUDA sweep](data/cuda.csv) · [Longer-deadline CUDA runs](data/cuda-extended.csv)

| Method | Largest lattice with energy | Solver time (s) | Sweep outcome |
| --- | ---: | ---: | --- |
| Sparse ED | 4×4 | 0.53 | 4×5 reached the RSS limit |
| Quimb DMRG | 24×24 | 154.22 | 32×32 reached the five-minute deadline |
| TeNPy DMRG | 16×16 | 80.37 | 16×16 completed in the five-minute sweep |
| Quimb Simple Update, CPU | 32×32 | 79.65 | Largest size tested in the five-minute sweep |
| Quimb Simple Update, CUDA | 24×24 | 220.21 | 32×32 reached the five-minute deadline |
| Quimb Full Update | 6×6 | 199.15 | Largest size tested in the five-minute sweep |
| Quimb Simple → Full Update, CPU | 10×10 | 582.98 | 40 SU sweeps and 48 FU sweeps at τ = 0.1 |
| YASTN NTU, CPU | 10×10 | 152.89 | Eight sweeps at τ = 0.15 |
| YASTN NTU, CUDA | 3×3 | 273.48 | Returned energy. The Néel-order measurement reached the five-minute deadline. |
| NetKet sampled | 10×10 | 223.10 | Marshall size sweep at 40 updates and 512 samples |

![Estimated CPU update time versus lattice size](scaling-runtime.png)

![Energy per spin versus lattice size](scaling-energy.png)

Both scaling plots extend through 256 spins.

The runtime plot estimates update time as the median measured step time multiplied by the step count. For SU → FU, it computes that product for each phase and adds the two estimates. The estimate covers sweeps or optimizer updates and excludes setup and final measurements. DMRG uses the sweeps it completed under the six-sweep cap. Matching completed runs contribute their median estimate. The timed cold Full Update series reaches 4×6. The 6×6 retry completed six of its 16 sweeps within five minutes. [Raw step timings](data/) · [Cold Full Update timing retry](data/step-times-full-large-retry.csv)

The archived YASTN timing pass used logical CPU 0. It measured one sweep at each of τ = 0.3, 0.1, 0.03, and 0.01, then multiplied the median by 16. The estimates increased across all eight lattice sizes. The 3×4 reference gave 20.75 s and 19.30 s, with a median of 20.02 s. An earlier unpinned pass shifted from 10.51 s and 9.86 s to 3.38 s and 2.82 s per sweep within the 4×5 run, while Windows still reported battery power. On the four smallest lattices, the unpinned four-sweep estimates agreed within 11% with the medians from two full 16-sweep repeats in the same slower timing regime. [Pinned pass](data/step-times-yastn-pinned.csv) · [Reference repeat](data/step-times-yastn-anchor.csv) · [Unpinned pass](data/step-times-yastn-matched.csv) · [Full-sweep repeats](data/step-times-yastn-small-repeats.csv)

The archived D = 2 SU runs show variation at large sizes. The two 24×24 estimates were 69.12 s and 172.94 s, with a median of 121.03 s. The completed 32×32 run gave 69.70 s. [Initial SU timings](data/step-times-simple-large.csv) · [Repeats at 16×16 and 24×24](data/step-times-simple-large-awake.csv) · [32×32 retry](data/step-times-simple-large-retry.csv)

D = 2 Simple Update and cold-start Full Update use 16 sweeps, four at each of τ = 0.3, 0.1, 0.03, and 0.01. D = 4 Simple Update uses 128 sweeps, 32 at each time step. Each cold FU gate allowed up to four local fit iterations. NetKet timing uses 40 optimizer updates from Marshall initialization. The NetKet energy curve uses up to 200 updates, with 40 for lattices that ran only in the initial size sweep. Sparse ED provides the small-lattice energy reference. [Five-minute size sweep](data/size-300s.csv) · [Five-minute PEPS sweep](data/peps-300s.csv) · [D = 4 Simple Update sweep](data/peps-su-cpu-d4-128-sweeps.csv) · [Marshall scaling sweep](data/netket-marshall-scaling.csv)

The D = 4 Simple Update curve uses 4×6 at 24 spins and width-three strips at 36 and 48 spins. The 16-sweep 6×6 trial hit the five-minute deadline during the solve. At 128 sweeps, solver time was 75.16 s on 4×6 and 16.84 s on 3×16. [D = 4 extension](data/peps-su-cpu-d4-128-sweeps-extension.csv) · [16-sweep size sweep](data/peps-su-cpu-d4-sizes.csv)

### Tuned schedules by lattice

`spin-scale --peps-schedule tuned` uses the time steps selected on 6×6. Simple → Full caps the SU warm-up at 64 sweeps. It hands off when the energy per spin changes by at most 0.002 in each of two consecutive four-sweep blocks at the same time step. FU uses τ = 0.1, grouped environment refresh, and two fit iterations per gate. It checks energy every two sweeps and retains the preceding state if the increase exceeds 0.0002 per spin. The FU cap is 48 sweeps, with 120 on the six-spin D = 2 rectangle where longer training improved the energy. NTU uses τ = 0.15 for 48 sweeps at D = 2 through 16 spins, and eight sweeps above 16 spins.

The tuned size runs use the open J₁ = 1, J₂ = 0.5 model, D = 2, and boundary cap 16. Seed 0 is standard, with seed 4 on the 4×6 Simple → Full point to match its screened starting state. Each plotted energy uses the tested schedule with the lowest median energy for its method, bond dimension, and lattice. The runtime curve uses that same schedule and counts all attempted sweeps, including a rejected FU block. The main sweep and the extended small-lattice sweep were pinned to logical CPUs 0 and 4, respectively. The NTU runtime drops at 4×5, where its budget decreases from 48 sweeps to eight.

On 6×6 the tuned preset reproduced the selected checkpoints of −0.448805 per spin for Simple → Full and −0.441486 for NTU. On 4×6, 40 SU sweeps and 48 FU sweeps reached −0.443714 per spin, compared with −0.444166 for the earlier run with 64 SU and 16 FU sweeps. [Tuned FU on 4×6](data/tuned-fu-4x6.csv)

| Lattice | SU sweeps | FU retained / attempted | Simple → Full E/N | NTU sweeps | NTU E/N |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2×2 | 24 | 48 / 48 | −0.414282 | 48 | −0.397767 |
| 3×2 | 16 | 120 / 120 | −0.417948 | 48 | −0.410271 |
| 3×3 | 24 | 48 / 48 | −0.418513 | 48 | −0.418370 |
| 3×4 | 28 | 48 / 48 | −0.429731 | 48 | −0.428050 |
| 4×4 | 40 | 48 / 48 | −0.437108 | 48 | −0.435604 |
| 4×5 | 40 | 44 / 46 | −0.439392 | 8 | −0.431080 |
| 4×6 | 40 | 48 / 48 | −0.443714 | 8 | −0.434649 |
| 5×6 | 40 | 48 / 48 | −0.446008 | 8 | −0.438526 |
| 6×6 | 40 | 48 / 48 | −0.448805 | 8 | −0.441486 |
| 6×8 | 40 | 48 / 48 | −0.442601 | 8 | −0.442036 |
| 8×8 | 40 | 48 / 48 | −0.449025 | 8 | −0.445720 |
| 8×10 | 32 | 48 / 48 | −0.456086 | 8 | −0.446934 |
| 10×10 | 40 | 48 / 48 | −0.446027 | 8 | −0.448435 |

The 120-sweep FU trials improved the 3×2 D = 2 energy by 0.00637 per spin. The other lattices through 4×4 had lower energies with the 48-sweep budget. Increasing NTU from eight to 48 sweeps lowered the D = 2 energy at every small lattice by 0.00765 to 0.01617 per spin. The table includes 3×3 for completeness. [Full Update sweep](data/tuned-fu.csv) · [Large Full Update sweep](data/tuned-fu-large.csv) · [NTU sweep](data/tuned-ntu.csv) · [Large NTU sweep](data/tuned-ntu-large.csv) · [Small FU trials](data/tuned-small-fu.csv) · [Small NTU trials](data/tuned-small-ntu.csv)

```sh
spin-scale --stage size --methods peps-simple-full yastn --sizes 3x2 4x4 6x6 --peps-schedule tuned --time-steps --order-max-sites 0 --timeout-seconds 600 --output research/scaling/data/tuned-recheck.csv
```

### D = 2 convergence

The convergence figure covers all 13 lattices from 2×2 through 10×10. Each row shows SU warm-up, FU refinement, and NTU against accumulated imaginary time, β = Στ. FU starts at its SU handoff time, and NTU follows its own clock from zero. The markers show energies measured every four SU sweeps and every two FU or NTU sweeps. Dotted lines mark the ED ground energy where available. Rejected FU checkpoints appear as crosses. [Convergence figure](peps-convergence.png) · [Checkpoint CSV directory](data/)

```sh
python research/scaling/peps_convergence.py --size 4x4 --method quimb
python research/scaling/peps_convergence.py --size 4x4 --method ntu
python research/scaling/peps_convergence.py --plot research/scaling/peps-convergence.png
```

The checkpoint files include sweeps and imaginary time. Pass `--axis sweeps` when plotting to use sweep counts within each phase.

### Adaptive time steps

`spin-scale --peps-schedule adaptive` tries smaller SU warm-up steps and reduces NTU's step when the energy levels off. Both use the magnitude of the energy change per spin. The tolerance scales with τ to compare changes per unit of imaginary time.

- **SU → FU.** The first attempt uses τ = 0.1 and checks energy after each sweep. Two successive changes within ε = 0.004 before sweep 10 restart SU from the original tensors at τ = 0.05, then 0.025 if needed. From sweep 10 onward, that signal or the 16-sweep cap hands the state to FU. The FU settings match the tuned baseline. `--peps-warmup-taus`, `--peps-warmup-energy-tolerance`, and `--peps-warmup-steps-per-tau` set the trial parameters.
- **NTU.** Start at τ = 0.15 and check energy every two sweeps. Two consecutive blocks whose energy changes average at most ε = 0.0015 per spin per sweep trigger τ = 0.075, then 0.0375. The run stops at the last plateau or when a stage reaches 20 sweeps. It returns the lowest measured checkpoint. `--peps-ntu-energy-tolerance` and `--peps-steps-per-tau` control the threshold and per-stage cap.

The baseline and adaptive traces use D = 2 and the same initial seeds per lattice. The figure compares the adaptive preset with the tuned baseline. Dashed SU traces mark discarded attempts, diamonds mark reductions in τ, and crosses mark finite rejected checkpoints. Sweep timing counts every attempted sweep. Solver time includes checkpoint contractions. [Adaptive convergence figure](peps-adaptive-convergence.png) · [SU → FU data](data/adaptive-peps-fu.csv) · [NTU data](data/adaptive-peps-ntu.csv)

The SU warm-up at τ = 0.1 improved the 2×2 and 3×2 energies by 0.00055 and 0.00028 per spin. For 4×6, 16 SU sweeps reached β = 1.6 and left the final FU energy 0.01490 above the tuned baseline. Starting SU at τ = 0.2 with ε = 0.002 gave 27 SU sweeps at 4×6 and final energy −0.443538 per spin, 0.000175 above the baseline. The same settings left differences of 0.000211 at 3×4 and 0.002664 at 4×4. A 2×2 probe with ε = 0.017 retried after five sweeps at τ = 0.1 and eight at 0.05. It handed off after 14 sweeps at 0.025 and used 27 SU sweeps in total. [τ = 0.2 trial](data/adaptive-peps-fu-tau02.csv) · [4×6 trial](data/adaptive-peps-fu-tau02-4x6.csv) · [2×2 retry trace](data/adaptive-peps-fu-retry.csv)

The tighter NTU threshold ε = 0.0005 and a per-stage cap of 24 used 24–28 sweeps in place of 48 on the small lattices. The 2×2 energy decreased by 0.00097 per spin. The remaining differences were within 0.00068 per spin. [Tighter NTU trials](data/adaptive-peps-ntu-eps0005.csv)

| Lattice | Fixed NTU E/N at 48 sweeps | Adaptive NTU sweeps | Adaptive NTU E/N |
| --- | ---: | ---: | ---: |
| 2×2 | −0.397767 | 28 | −0.398733 |
| 3×2 | −0.410271 | 26 | −0.409592 |
| 3×3 | −0.418370 | 24 | −0.417974 |
| 3×4 | −0.428050 | 24 | −0.427586 |
| 4×4 | −0.435604 | 26 | −0.435146 |

In a sequential same-core NTU comparison, wall time changed from 26.9 to 16.5 s at 2×2 and from 121.1 to 68.2 s at 3×4. Per-sweep times also differed between runs. At 6×6, the adaptive preset used 22 sweeps and reached −0.447464 per spin, compared with −0.441486 after eight tuned sweeps. It took 563 s wall time, with 334 s of solver time outside the sweeps. [Fixed timing pair](data/adaptive-peps-timing-tuned.csv) · [Adaptive timing pair](data/adaptive-peps-timing-adaptive.csv) · [6×6 NTU trial](data/adaptive-peps-ntu-6x6.csv)

```sh
spin-scale --stage size --methods peps-simple-full yastn --sizes 2x2 3x2 3x4 4x4 --peps-schedule adaptive --time-steps --order-max-sites 0 --output research/scaling/data/adaptive-recheck.csv
python research/scaling/peps_convergence.py --plot research/scaling/peps-adaptive-convergence.png --compare-adaptive research/scaling/data/adaptive-recheck.csv
```

### Bond dimension three

The D = 3 runs use boundary cap 16 to measure energy. Each worker uses one BLAS thread and is pinned to a logical CPU. The sweeps at different sizes ran concurrently. The plots use plus-sign markers for D = 3 SU → FU and NTU. Each point uses the tested configuration with the lowest median energy for that lattice and method, together with its measured sweep timings. The retained sweep count records how many sweeps produced the reported state. The update time estimate also includes sweeps that were attempted and rolled back.

Through 4×4, the SU warm-up starts at τ = 0.2, with a 10-sweep minimum, 32-sweep cap per attempt, and ε = 0.002 per spin. The first FU runs use τ = 0.1, up to 32 sweeps, grouped refresh at environment cap 8, and two local fit steps. The 2×2 and 3×2 trials also tested τ = 0.05 and environment cap 16. NTU uses adaptive steps of 0.15, 0.075, and 0.0375 through 4×4, with ε = 0.0005 and a 24-sweep cap per step. [Small SU → FU trials](data/d3-fu-small.csv) · [Finer FU step](data/d3-fu-small-finer.csv) · [Small NTU trials](data/d3-ntu-small.csv)

### Small lattices against exact diagonalization

Errors are differences from the ED ground energy per spin. The energy plot shows D = 4 checks as square markers. At 2×2, halving the FU time step and doubling its budget from 48 to 96 sweeps further reduced the D = 4 error from 0.00204 to 0.00049. At 3×4, Simple → Full retained 18 FU sweeps after 32 SU sweeps. [D = 4 FU trials](data/accuracy-d4-fu.csv) · [Finer FU time step](data/accuracy-d4-fu-finer.csv)

| Lattice | ED E/N | D = 2 SU → FU error | D = 4 SU → FU error | D = 2 NTU error | D = 4 NTU error |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2×2 | −0.437500 | 0.023218 | 0.000493 | 0.039733 | 0.000026 |
| 3×2 | −0.446314 | 0.028367 | 0.005103 | 0.036044 | 0.001292 |
| 3×4 | −0.461209 | 0.031478 | 0.002655 | 0.033159 | 0.003983 |
| 4×4 | −0.469097 | 0.031989 | — | 0.033493 | 0.005604 |

At 3×2, the standard D = 4 NTU fit became unstable. Its energy turned positive after 32 sweeps at τ = 0.15. Reducing τ to 0.05 delayed the energy increase. With `--peps-ntu-regularized-fit`, the 32-sweep run at τ = 0.15 reached −0.445022 per spin. This option regularizes the YASTN truncation metric (`fix_metric=1`), tests EAT and SVD initializations, uses pseudoinverse cutoffs of 10⁻⁸, 10⁻⁶, and 10⁻⁴, and allows eight iterations per local fit. The D = 4 runs at 2×2 and 3×4 used 32 sweeps with the standard fit. [D = 4 NTU trials](data/accuracy-d4-ntu.csv) · [3×2 time-step trace](data/ntu-3x2-d4-trace.csv) · [Regularized 3×2 run](data/accuracy-d4-ntu-3x2-regularized.csv)

At 4×4, D = 4 NTU reached −0.463494 per spin in 24 sweeps at τ = 0.15. The D = 4 FU runs reached their RSS limits. The first run used an environment cap of 16 and a 4 GiB RSS limit. The retry used an environment cap of eight and an 8 GiB RSS limit. At D = 3 with an environment cap of eight, 40 SU and 20 retained FU sweeps reached −0.460179 per spin, 0.008918 above ED. [24-sweep NTU run](data/accuracy-d4-ntu-4x4-retry.csv) · [4 GiB FU run](data/accuracy-d4-fu-4x4.csv) · [8 GiB FU retry](data/accuracy-d4-fu-4x4-env8.csv) · [D = 3 FU run](data/accuracy-d3-fu-4x4-env8.csv)

### Warm-start sweep counts

The archived Simple → Full runs used D = 2 and 64 SU sweeps, with 16 SU sweeps at each time step. The timing pass used one FU sweep at each of τ = 0.1 and 0.03, grouped environment refresh, and one local fit iteration per gate. The extended energy runs used τ = 0.1, 0.03, and 0.01, grouped environment refresh, and two fit iterations per gate. The 8×8 and 10×10 energy points used measured checkpoints from trials that reached the deadline during further refinement. [Energy sweep](data/peps-simple-full-cpu-sizes.csv) · [Warm-start data](data/peps-warm-start.csv) · [Larger-lattice data](data/peps-warm-scaling.csv) · [Step timing pass](data/step-times-simple-full.csv)

| Lattice | SU sweeps | FU sweeps for energy | FU sweeps for runtime |
| --- | ---: | ---: | ---: |
| 2×2 | 64 | 2 | 2 |
| 3×2 | 64 | 2 | 2 |
| 3×3 | 64 | — | 2 |
| 3×4 | 64 | 6 | 2 |
| 4×4 | 64 | 2 | 2 |
| 4×5 | 64 | 2 | 2 |
| 4×6 | 64 | 16 | 2 |
| 5×6 | 64 | 36 | 2 |
| 6×6 | 64 | 36 | 2 |
| 6×8 | 64 | 24 | 2 |
| 8×8 | 64 | 1 | 2 |
| 8×10 | 64 | 2 | 2 |
| 10×10 | 64 | 2 | 2 |

The fixed-schedule extensions lowered the boundary-MPS energy estimate at all four sizes, using measurement cap 16 throughout. The initial timing on the smaller lattices projected over ten minutes for 36 sweeps on 6×8, so that lattice used 24. [36-sweep runs](data/peps-simple-full-36-sweeps.csv) · [24-sweep run](data/peps-simple-full-24-sweeps.csv)

| Lattice | Previous E/N | Extended FU E/N | Extended run wall time |
| --- | ---: | ---: | ---: |
| 4×6 | −0.414357 | −0.421070 | 272.91 s |
| 5×6 | −0.436806 | −0.445253 | 382.93 s |
| 6×6 | −0.423403 | −0.439947 | 516.20 s |
| 6×8 | −0.436154 | −0.440690 | 116.59 s |

On 4×6, a screen of six seeds after the same 64 SU sweeps identified seed 4 at −0.443103 per spin. The energy-monitored Full Update schedule took eight sweeps at τ = 0.1, four at 0.03, and four at 0.01. It reached −0.444166 per spin, with a shift below 2 × 10⁻¹¹ between measurement caps 16 and 32. This checkpoint appeared in the earlier energy plot. Both seed-0 controls, with 24 and 64 SU sweeps, showed large energy excursions during the τ = 0.1 stage and reached their FU time budgets. On the same lattice, D = 2 YASTN NTU gave −0.439931 and Quimb DMRG at M = 16 gave −0.456513. [Seed screen](data/peps-4x6-d2-seed-screen.csv) · [Handoff trials](data/peps-4x6-d2-handoff.csv) · [YASTN reference](data/peps-300s.csv) · [DMRG reference](data/large.csv)

## Imaginary-time handoff and refinement on 6×6

The size benchmarks use τ = 0.3, 0.1, 0.03, and 0.01 for SU, cold-start FU, and NTU, with four sweeps per step at D = 2. The SU warm-up uses sixteen per step. The longer warm-start FU runs use τ = 0.1, 0.03, and 0.01. Each NTU sweep applies the forward and reverse gate lists with half steps, so its accumulated time increases by one full τ.

The first study compared the original steps with half steps at matched imaginary time. The final E/N changed by −0.001250 for SU, +0.000022 for FU, and +0.000096 for NTU. The follow-up uses the original step sizes. [First study checkpoints](data/imaginary-time-6x6.csv)

SU hands off after two consecutive four-sweep blocks at the same τ each change E/N by at most 0.002. The observed handoff was at sweep 40 and imaginary time 6.64, saving 24 sweeps from the fixed warm-up. Its last two block changes were 0.000662 and 0.000618 per spin.

| Method | τ and completed sweeps | Total imaginary time |
| --- | --- | ---: |
| SU | 16 at 0.3, 16 at 0.1, 8 at 0.03 | 6.64 |
| FU after SU | 48 at 0.1, 10 at 0.03 | 5.10 |
| NTU reference | 4 each at 0.3, 0.1, 0.03, and 0.01 | 1.76 |

All traces use D = 2, J₁ = 1, J₂ = 0.5, and seed 0. FU counts sweeps and imaginary time from its SU handoff. It uses grouped environment refresh, environment cap 16, and two local fit iterations per gate. Energy measurements use boundary cap 16, with a cap-32 check at each endpoint.

FU checks the energy every two sweeps and retains the preceding state if E/N rises by more than 0.0002. It rejected sweep 60 and retained sweep 58 at E/N = −0.449015. The cap-32 check gave −0.449018. The earlier 24-sweep FU run ended at −0.434344 at imaginary time 1.12 after 64 SU sweeps. The last two retained FU sweeps lowered E/N by 0.000016. The exploratory run through all 72 planned sweeps showed a large energy rise in the final τ = 0.01 stage. [Exploratory trace](data/imaginary-time-unguarded-6x6.csv)

![6×6 energy histories versus sweeps and imaginary time](imaginary-time-6x6.png)

Markers show measured checkpoints. Gray dashed lines show the earlier fixed SU and FU schedules. Vertical lines on the right mark changes in τ. The NTU trace comes from the first study. [Follow-up checkpoints](data/imaginary-time-adaptive-6x6.csv)

Use `--su-epsilon` to adjust the handoff threshold and `--data` to choose a fresh CSV path for another run.

```sh
python research/scaling/imaginary_time.py
python research/scaling/imaginary_time.py --plot research/scaling/imaginary-time-6x6.png
```

### Coarser FU and shorter NTU

Both FU proposals start from the same 40-sweep SU state and target FU imaginary time 4.8. The two-sweep energy guard also checks a shorter block at the end of an odd-length stage.

| FU schedule | Sweeps to reach 4.8 | E/N measured at 4.8 |
| --- | ---: | ---: |
| 48 at 0.1 | 48 | −0.448805 |
| 24 at 0.2 | 24 | −0.445469 |
| 10 at 0.3, 5 at 0.2, 8 at 0.1 | 23 | −0.444535 |

The constant-step run retained sweep 22 at E/N = −0.445685 and imaginary time 4.4 after the guard rejected sweep 24. The additional ten sweeps at τ = 0.03 in the previous reference lowered E/N by 0.000210, from −0.448805 to −0.449015.

![FU and NTU schedule comparison on 6×6](imaginary-time-schedules-6x6.png)

The FU curves show retained checkpoints, and the vertical guide marks imaginary time 4.8. For NTU at imaginary time 1.6, the original eight sweeps gave E/N = −0.445204. Eight sweeps at τ = 0.15 followed by eight at 0.05 gave −0.445071, an increase of 0.000132 per spin. [Schedule comparison checkpoints](data/imaginary-time-schedules-6x6.csv)

```sh
python research/scaling/imaginary_time.py --compare-schedules
python research/scaling/imaginary_time.py --compare-schedules --plot research/scaling/imaginary-time-schedules-6x6.png
```

## Accuracy and solver budgets

The [CPU sweep](data/cpu.csv) varies one parameter at a time within each listed comparison. The table shows absolute deviations from ED on the same lattice. The MPS runs use six sweeps and the PEPS runs use four sweeps per time step.

| Method and lattice | Budget | Solver time (s) | Energy error per site | Néel m² error |
| --- | ---: | ---: | ---: | ---: |
| Quimb DMRG, 4×4 | M = 4 | 0.37 | 0.03472 | 0.02851 |
| Quimb DMRG, 4×4 | M = 16 | 0.54 | 0.003344 | 0.005746 |
| Quimb DMRG, 4×4 | M = 64 | 1.29 | 0.0000593 | 0.000128 |
| TeNPy DMRG, 4×4 | M = 64 | 1.99 | 0.0000589 | 0.000144 |
| Quimb Full Update, 3×2 | D = 2 | 2.03 | 0.04224 | 0.01687 |
| Quimb Full Update, 3×2 | D = 4 | 1.75 | 0.02104 | 0.01174 |

On 6×6, Quimb reached M = 64 in 11.94 s and TeNPy reached M = 128 in 11.14 s. Their energies per site were −0.476179 and −0.478317, with Néel m² of 0.09058 and 0.09302. These are measurements of the prepared states. TeNPy uses `max_trunc_err=1.0` in the sweep to retain low-rank approximations. [Extended bond-dimension sweep](data/large.csv)

The 3×4 Simple Update sweep illustrates the effect of optimization budget. At D = 4, increasing from four to sixteen sweeps per time step lowered energy error per site from 0.1970 to 0.00524 and Néel m² error from 0.0909 to 0.0114. Solver time rose from 0.80 s to 1.96 s. D = 8 returned an energy in 20.04 s, and the order measurement hit the case timeout. On 6×6, the D = 3 order measurement hit the RSS budget after the solver returned energy. The D = 1 recheck in `data/large.csv` uses the exact product-state moments. [PEPS refinement sweep](data/peps-refinement.csv)

### Simple Update convergence by bond dimension

A D = 4 PEPS can represent any D = 2 state by padding its virtual bonds with zeros. Simple Update evolves a particular initial state and truncates each gate with a local environment approximation. The 16-sweep D = 4 runs sometimes remained far from their eventual energy. Padding the same random D = 2 start to D = 4 with small noise in the new entries improved the short D = 4 run in seven of eight cases. [Finite-PEPS convergence procedure](https://arxiv.org/pdf/1405.3259#page=10) · [Quimb bond expansion](https://quimb.readthedocs.io/en/main/autoapi/quimb/tensor/tensor_core/index.html#quimb.tensor.tensor_core.TensorNetwork.expand_bond_dimension)

The table reports two-seed median energy errors per spin against ED. The PEPS states were contracted to dense vectors row by row to measure their exact energies. At 64 sweeps, D = 4 had lower energy in seven of eight matched runs, with the 3×3 seed-0 run still improving. At 128 sweeps, D = 4 had lower energy in all eight. On 3×4 at 128 sweeps, median Néel m² error was 0.01858 at D = 2 and 0.01161 at D = 4. [Exact-observable controls](data/peps-su-accuracy-d2-d4.csv) · [16-sweep timing data](data/peps-su-cpu-d4-sizes.csv)

| Lattice | D = 2, 16 sweeps | D = 4, 16 sweeps | D = 2, 128 sweeps | D = 4, 128 sweeps |
| --- | ---: | ---: | ---: | ---: |
| 3×2 | 0.06268 | 0.08744 | 0.03586 | 0.00132 |
| 3×3 | 0.15402 | 0.12810 | 0.02000 | 0.00210 |
| 3×4 | 0.12149 | 0.20202 | 0.03124 | 0.00407 |
| 4×4 | 0.15405 | 0.17940 | 0.03169 | 0.00583 |

## Full Update after Simple Update

The warm start runs sixteen Simple Update sweeps at each of τ = 0.3, 0.1, 0.03, and 0.01. The matched refinement control starts from the same prepared state and runs two more sweeps at each of τ = 0.1, 0.03, and 0.01 using either Simple or Full Update. The cold Full Update baseline runs four sweeps at each of the original four time steps from the seeded random PEPS. All PEPS errors below use exact dense contractions of the final states against ED. Solver time includes state preparation and the boundary-MPS energy evaluation. [Warm-start benchmark data](data/peps-warm-start.csv)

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

All four 3×4 trials at D = 4 reached the FU stopping criterion. The coarse SU schedule hit its 24-sweep cap for both seeds. Energies and Néel m² below come from exact contraction, with errors relative to ED. Wall time includes SU preparation, FU, and energy and order measurements through the final FU checkpoint. [Checkpoint data](data/peps-adaptive-handoff.csv)

| Seed | SU sweeps | FU sweeps | SU checkpoint energy error per spin | Continued SU error | SU → FU error | Final Néel m² error | Wall time (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 24 | 24 | 0.00899 | 0.00478 | 0.00282 | 0.00124 | 129.59 |
| 0 | 64 | 18 | 0.00524 | 0.00462 | 0.00249 | 0.00085 | 96.95 |
| 1 | 24 | 26 | 0.01158 | 0.00536 | 0.00352 | 0.00006 | 136.92 |
| 1 | 64 | 24 | 0.00840 | 0.00602 | 0.00345 | 0.00127 | 128.76 |

The coarse handoff needed more FU sweeps on both seeds. The 64-sweep schedule gave the lower energy for each seed, while the coarse handoff gave seed 1 a lower order-parameter error. The final energy gap between seeds exceeded the difference between SU schedules on either seed. Both seeds continued improving past the first few FU sweeps.

On 6×6 at D = 2, the adaptive schedule switched after 40 SU sweeps. The final energies below use boundary cap 32. The stopping rule used cap 16, which agreed within 0.000003 per spin at the handoff and final checkpoints. [6×6 checkpoint data](data/peps-adaptive-6x6.csv)

| SU schedule, seed 0 | SU sweeps | FU sweeps | SU checkpoint E/N | Continued SU E/N | SU → FU E/N | Wall time (s) | FU stop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Adaptive | 40 | 50 | −0.419277 | −0.448197 | −0.448929 | 189.90 | Time budget at τ = 0.01 |
| Fixed | 64 | 50 | −0.421183 | −0.448593 | −0.449039 | 163.46 | Plateau at τ = 0.01 |

Most of the energy decrease from the SU checkpoint also came from continuing SU. FU lowered E/N by another 0.00073 with the adaptive handoff and 0.00045 with the fixed schedule. The two final FU energies differed by 0.00011 per spin. Both outcomes use a single seed on 6×6 and the benchmark's fixed D.

```sh
python research/scaling/peps_handoff.py --handoffs coarse legacy --output research/scaling/data/peps-adaptive-handoff.csv
python research/scaling/peps_handoff.py --rows 6 --cols 6 --bond-dim 2 --seeds 0 --output research/scaling/data/peps-adaptive-6x6.csv
```

### Larger lattices

Each pair starts from the same seeded Simple Update checkpoint and refines with the same time steps. The SU warm-up uses sixteen sweeps at each of four time steps, or 64 sweeps and 7.04 total imaginary time, unless noted. The FU schedule uses one sweep per time step. The schedules start at τ = 0.1 and add 0.03 and 0.01 when the selected sweep count permits. Energies on 4×4 use exact contraction of the PEPS, and larger-lattice energies use boundary-MPS contraction. Solver seconds include the warm-up, the listed Full Update sweeps, and their final energy measurement. The worker deadline covers the controls and contraction checks too. [Raw PEPS scaling data](data/peps-warm-scaling.csv)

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

The Marshall initialization adds a checkerboard phase to the RBM's trainable visible biases. Training uses the physical J₁–J₂ Hamiltonian. All runs below used 40 sampled updates and one hidden unit per spin. Exact summation over each trained state and comparison with ED gives the variational energy error per spin. The 3×4 and 4×4 values are medians across three training seeds. [Marshall phase in neural quantum states](https://doi.org/10.1103/PhysRevResearch.2.033075) · [Raw results](data/netket-estimation.csv)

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

### NetKet continuation

Replaying the 40 updates with seed 0 reproduced the archived estimates on 6×6, 6×8, 8×8, and 10×10. The continuations used kernel stochastic reconfiguration with the same Marshall-initialized RBM, 512 samples per update, learning rate 0.05, and diagonal shift 0.01. On 10×10, updates 121–200 started from the saved 120-update variational and sampler state. [6×6 data](data/netket-6x6-continuation.csv) · [6×8 data](data/netket-6x8-continuation.csv) · [8×8 data](data/netket-8x8-continuation.csv) · [10×10 data](data/netket-10x10-continuation.csv) · [10×10 resumed run](data/netket-10x10-resumed.csv)

| Lattice | E/N at 40 updates | E/N at 200 updates |
| --- | ---: | ---: |
| 6×6 | −0.454501 ± 0.000747 | −0.461668 ± 0.000632 |
| 6×8 | −0.448360 ± 0.000645 | −0.461149 ± 0.000646 |
| 8×8 | −0.431410 ± 0.000730 | −0.455847 ± 0.000510 |
| 10×10 | −0.382586 ± 0.000798 | −0.446096 ± 0.000459 |

Each frozen-state check used 4,096 samples from separate chains, with 64 discarded samples per chain. The energy figure uses these 200-update estimates at 6×6, 6×8, 8×8, and 10×10. The final variational and sampler states are available as local checkpoints. [6×6 checkpoint](data/netket-6x6-continuation-200.mpack) · [6×8 checkpoint](data/netket-6x8-continuation-200.mpack) · [8×8 checkpoint](data/netket-8x8-continuation-200.mpack) · [10×10 checkpoint](data/netket-10x10-resumed-200.mpack)

```sh
python research/scaling/netket_continue.py --size 6 --iterations 200 --output research/scaling/data/netket-6x6-continuation.csv
python research/scaling/netket_continue.py --size 6 --cols 8 --iterations 200 --output research/scaling/data/netket-6x8-continuation.csv
python research/scaling/netket_continue.py --size 8 --iterations 200 --output research/scaling/data/netket-8x8-continuation.csv
python research/scaling/netket_continue.py --iterations 120 --output research/scaling/data/netket-10x10-continuation.csv
python research/scaling/netket_continue.py --resume research/scaling/data/netket-10x10-continuation-120.mpack --completed-iterations 120 --iterations 200 --output research/scaling/data/netket-10x10-resumed.csv
```

## RTX 4080 measurements

![CPU and GPU PEPS wall time versus number of spins at D = 2](peps-wall-time-d2.png)

![CPU and GPU PEPS wall time per sweep versus number of spins at D = 4](peps-wall-time-d4.png)

The D = 2 plot reports end-to-end FP64 wall time for 16 sweeps, with medians for matching completed runs and a boundary bond cap of 16. The D = 4 plot starts at 3×2. Its Simple Update lines show the median of four FP64 sweeps at τ = 0.1 from a seeded random PEPS. The timer covers evolution from 3×2 through 10×10, with a 6×8 SU point at 48 spins. Startup and device transfer are timed separately. The SU benchmark ends after evolution. [D = 2 SU and NTU data](data/peps-300s.csv) · [GPU FU at D = 2](data/peps-full-cuda-d2.csv)

On 10×10, the SU median was 0.313 s per sweep on CPU and 2.52 s on the RTX. CPU was faster on all 11 SU lattices in this run. [10×10 SU CPU trace](data/d4-su-sweeps-ac-10x10-cpu.csv) · [10×10 SU GPU trace](data/d4-su-sweeps-ac-10x10-cuda.csv)

The D = 4 Full Update lines show the median of all four timed sweeps at each size. When a configuration has repeats, the plot uses the median of its per-run values. The CPU and GPU timing runs were taken on AC power.

Both devices use the same 16-sweep CPU SU warm-up, grouped environment refresh, τ = 0.1, two local fit iterations per gate, a bond cap of 16 for the environment, and in-process `auto` contraction-path search. Evolution uses FP32 and the final energy is evaluated in FP64 with a boundary bond cap of 16. The sweep timer covers FU computation, including the first sweep's path planning. Subsequent sweeps reuse cached paths where possible. SU warm-up, worker startup, GPU transfer, and final energy evaluation are timed separately. CPU evolution uses NumPy on the Core i9-13900HX with four BLAS threads. GPU evolution uses Torch on the RTX 4080 Laptop GPU.

The plotted FU runs use a Hermitian pseudoinverse with a relative eigenvalue-magnitude cutoff of 10⁻⁵ in each local fit. On 4×4, it completed all four GPU sweeps after the native FP32 fit failed. Open FU markers flag CPU–GPU energy gaps above 0.001 per spin. The native trials and plotted traces are in `data/d4-fu-wall-*.csv` and `data/d4-fu-rank-aware-*.csv`. Regenerate the figure with `python research/scaling/plot.py --peps-wall-time-d4`.

The matched 3×4 CPU FP64 control changed only the contraction optimizer. The median was 3.38 s per sweep with greedy paths and 3.12 s with `auto`. Both measured −0.37881122 per spin. The CPU native FP32 trial measured 3.14 s per sweep and −0.31344601 per spin. [Greedy CPU control](data/d4-fu-control-3x4-cpu-greedy-float64.csv) · [Auto CPU control](data/d4-fu-control-3x4-cpu-auto-float64.csv) · [Native FP32 CPU trial](data/d4-fu-wall-3x4-cpu-auto-float32.csv)

On 4×4, the rank-aware CPU precision control measured 12.20 s per sweep and −0.067142 per spin in FP64, compared with 13.23 s and −0.027562 per spin in FP32. [4×4 FP64 CPU control](data/d4-fu-rank-control-4x4-cpu-auto-float64.csv) · [4×4 FP32 CPU trace](data/d4-fu-rank-aware-4x4-cpu-auto-float32.csv)

The FU timing curves cross between 3×3 and 3×4. On 8×8, the four-sweep median was 41.42 s on the RTX and 147.16 s on CPU, a 3.55× GPU speedup. The final energies differ by 0.02718 per spin. [8×8 CPU trace](data/d4-fu-rank-aware-k4-ac-8x8-cpu-auto-float32.csv) · [8×8 GPU trace](data/d4-fu-rank-aware-k4-ac-8x8-cuda-auto-float32.csv)

On 10×10, the four-sweep median was 66.21 s on the RTX and 252.00 s on CPU, a 3.81× GPU speedup. Sweeps 2–4 ranged from 63.96 to 66.99 s on the RTX and from 250.02 to 252.62 s on CPU. The final energies were −0.234414 and −0.257761 per spin on CPU and GPU, respectively. [10×10 CPU trace](data/d4-fu-rank-aware-k4-ac-10x10-cpu-auto-float32.csv) · [10×10 GPU trace](data/d4-fu-rank-aware-k4-ac-10x10-cuda-auto-float32.csv)

```sh
python research/scaling/profile_full_update.py --device cuda --rows 10 --cols 10 --sweeps 4 --dtype float32 --energy-dtype float64 --optimizer auto --energy-optimizer auto --serial-path-search --fit-rcond 1e-5 --wall-only --output research/scaling/data/d4-fu-rank-aware-10x10-cuda-repeat.csv
python research/scaling/profile_full_update.py --simple-update --device cuda --rows 10 --cols 10 --sweeps 4 --output research/scaling/data/d4-su-sweeps-10x10-cuda-repeat.csv
```

Use `--device cpu` and a separate output file for the CPU trace.

The D = 2 CPU Full Update curve combines the original and extended size sweeps with measurements at 2×2 and 3×3. [CPU sweep](data/cpu.csv) · [Extended size sweep](data/size-300s.csv) · [D = 2 timings](data/peps-full-cpu-d2.csv)

At D = 2, Full Update took 25.25 s on CPU and 108.16 s on the RTX at 4×4. The RTX completed 4×5 in 188.44 s and reached the five-minute deadline at 4×6 and 6×6. The three-run GPU medians at 2×2, 3×2, and 3×3 were 8.14 s, 15.13 s, and 29.98 s. [2×2 and 3×2 repeats](data/peps-full-cuda-d2-small-repeats.csv) · [3×3 repeats](data/peps-full-cuda-d2-repeat.csv) · [4×5 run](data/peps-full-cuda-d2-n20.csv) · [6×6 run](data/peps-full-cuda-d2-n36.csv)

At D = 2, CPU was faster at every matched lattice for Simple Update and NTU. At the largest matched sizes, Quimb Simple Update took 43.62 s on CPU and 224.02 s on the RTX at 24×24. YASTN NTU took 5.71 s on CPU and 153.99 s on the RTX at 3×2.

In the earlier D = 4 end-to-end benchmark, Quimb Simple Update completed six CPU and RTX pairs on width-three strips through 3×16. Wall time was 10.15 s on CPU and 32.31 s on the RTX at 3×16, with 7.74 s and 26.29 s respectively in the solver. The 4×4 run hit the 4 GiB budget on both devices during the solve. [Earlier D = 4 timings](data/peps-d4-wall.csv)

Quimb Simple Update used the same initial state, D = 2, boundary bond cap 16, and four sweeps per time step for each CPU and CUDA pair. Across all matched FP64 runs, energy per site agreed within 2 × 10⁻¹¹ and measured Néel m² within 3 × 10⁻¹¹. [CUDA sweep](data/cuda.csv)

| Lattice | CPU solver time (s) | CUDA solver time (s) | Peak Torch allocation (MiB) |
| --- | ---: | ---: | ---: |
| 3×2 | 0.32 | 1.15 | 14.2 |
| 4×4 | 0.75 | 5.53 | 14.4 |
| 6×6 | 1.77 | 13.50 | 15.2 |
| 8×8 | 3.33 | 24.87 | 16.7 |

For Quimb at 3×4 and D = 4, float32 reduced CUDA solver time from 4.03 s to 2.95 s and peak Torch allocation from 42.3 MiB to 25.3 MiB. Energy per site changed by 4.06 × 10⁻⁶ and Néel m² by 2.20 × 10⁻⁶. The matching CPU solver run took 0.80 s. In the shorter 2×2 YASTN run, CPU and CUDA energies per site agreed within 5 × 10⁻¹⁵, with solver times of 0.81 s and 24.99 s. [Float32 check](data/cuda-float32.csv) · [Short YASTN CPU/CUDA pair](data/yastn-small.csv)

### Full Update on CUDA

Quimb supports CUDA tensors for the Full Update environments and local least-squares solves. Use `peps-full-cuda` for a cold start or `peps-simple-full-cuda` for CPU Simple Update followed by CUDA Full Update. In Python, use `solve_peps(model, update="simple-full", device="cuda")`. The CPU and CUDA comparisons use float64. PyTorch's CUDA least-squares driver assumes full rank, so ill-conditioned local fits can behave differently from CPU. [Quimb 2D algorithms](https://quimb.readthedocs.io/en/latest/tensor/tensor-2d.html) · [PyTorch least squares](https://docs.pytorch.org/docs/stable/generated/torch.linalg.lstsq.html)

On 3×4 at D = 4, three matched runs used 64 CPU SU sweeps and two FU sweeps at τ = 0.1 with grouped environment refresh. Energy per spin agreed within 8 × 10⁻¹³. The CPU median was 14.18 s in the solver and 16.52 s wall time. The RTX median was 15.77 s in the solver and 22.93 s wall time. The solver ranges were 13.66–14.41 s on CPU and 15.67–32.26 s on the RTX. [Matched FU timing data](data/peps-fu-cuda-repeat.csv)

```sh
spin-scale --output research/scaling/data/fu-cuda-repeat.csv --stage size --methods peps-simple-full peps-simple-full-cuda --sizes 3x4 --repeats 3 --peps-bond-dim 4 --peps-steps-per-tau 2 --peps-full-taus 0.1 --peps-full-environment-refresh group --peps-full-fit-steps 2 --order-max-sites 0
```

### Four-sweep Full Update at D = 4

On 3×4, the 16-sweep and four-sweep solver times were 156.16 s and 37.33 s on CPU, and 176.19 s and 42.11 s on the RTX. Each device showed a 4.18× reduction. The larger timing runs use four sweeps, skip Néel-order measurement, and use a five-minute deadline and 8 GiB memory caps. [16-sweep CPU data](data/peps-warm-start.csv) · [16-sweep GPU data](data/peps-full-cuda-d4.csv) · [Four-sweep data](data/peps-full-d4-four-sweeps.csv)

| Lattice | Sweeps | CPU wall time | RTX wall time |
| --- | ---: | ---: | ---: |
| 3×4 | 4 | 38.75 s | 45.97 s |
| 3×6 | 4 | 167.40 s | 175.12 s |
| 3×8 | 4 | Five-minute limit | Five-minute limit |
| 4×4 | 4 | 8 GiB host cap | 8 GiB device cap |
| 3×6 | 1 | 46.78 s | 47.96 s |
| 3×8 | 1 | 93.61 s | 98.51 s |
| 3×10 | 1 | 161.58 s | 172.34 s |

CPU wall time was lower in every completed pair. On the width-three one-sweep strips, RTX wall time was 2.5%, 5.2%, and 6.7% higher at 18, 24, and 30 spins. At 3×6, the solver took 45.08 s on CPU and 43.02 s on the RTX. Startup and other process overhead put the CPU ahead on wall time. The one-sweep CPU and RTX energies agreed within machine precision on all three strips. [3×8 four-sweep attempt](data/peps-full-d4-four-sweeps-long.csv) · [4×4 attempt](data/peps-full-d4-four-sweeps-wide.csv) · [One-sweep probes](data/peps-full-d4-one-sweep.csv)

The small 3×2 four-sweep runs differed by 0.15819 in energy per spin. A CPU diagnostic found that 180 of its 360 local fits had numerical rank 32 in a 64-dimensional system. This is consistent with the full-rank assumption of PyTorch's CUDA least-squares driver. On 3×4 and 3×6, the four-sweep CPU and RTX energies agreed within 4 × 10⁻¹² per spin. [PyTorch 2.8 least squares](https://docs.pytorch.org/docs/2.8/generated/torch.linalg.lstsq.html)

### 10×10 Full Update at D = 4

The profiles use the open-boundary Heisenberg model with J₁ = 1 and J₂ = 0.5 on the RTX 4080 Laptop GPU with PyTorch 2.8.0, CUDA 12.8, and Quimb 1.16.0. Every run starts from the same seed-0 state after 16 CPU Simple Update sweeps at τ = 0.3, 0.1, 0.03, and 0.01, with four sweeps at each step. Each FU sweep applies 342 gates at τ = 0.1, with eight grouped environment builds, an environment bond cap of 16, and two ALS fit iterations per gate. Energy uses FP64 boundary contraction with a bond cap of 16. Each GPU phase timer synchronizes CUDA before and after the operation. The environment timer includes tensor conditioning, and the fit timer includes contractions and least-squares solves.

| GPU evolution | Gates | Environments (s) | Fits (s) | FU sweep (s) | Energy evaluation (s) | Peak allocated (MiB) | Energy per spin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Greedy FP64](data/fu-profile-10x10-baseline.csv) | 98/342 | 54.91 | 231.47 | — | — | 6,184 | — |
| [Native `auto-hq` FP64](data/fu-profile-10x10-autohq.csv) | 342/342 | 222.13 | 316.98 | 543.10 | — | 109 | — |
| [Native `auto-hq` FP32](data/fu-profile-10x10-autohq-fp32.csv) | 342/342 | 30.92 | 304.47 | 339.06 | 65.42 | 59 | −0.218577640 |
| [In-process `auto` FP64](data/fu-profile-10x10-auto-serial.csv) | 342/342 | 221.29 | 97.13 | 322.36 | 25.58 | 117 | −0.218577606 |
| [In-process `auto` FP32, sweep 1](data/fu-profile-10x10-auto-serial-fp32.csv) | 342/342 | 31.08 | 87.93 | 122.58 | 25.92 | 110 | −0.218577603 |
| [In-process `auto` FP32, sweep 2](data/fu-profile-10x10-auto-serial-fp32.csv) | 342/342 | 31.34 | 20.12 | 55.25 | 10.50 | 110 | −0.231903321 |

Each row reports a single sweep or its completed prefix. GPU memory is peak PyTorch tensor allocation through that row, including a completed energy evaluation. The greedy worker reached its 300 s limit after 98 gates. With native `auto-hq` at the same precision, the same 98 fits took 77.41 s and peak CUDA tensor allocation fell from 6,184 MiB to about 109 MiB. That run completed its FU sweep and reached its 600 s limit during energy evaluation. On a separate 3×4 D = 4 check, the greedy, `auto`, and `auto-hq` paths gave exact-contraction energies that agreed within 10⁻¹⁰ per spin.

The in-process `auto` path search reduced sampled planning time in the first 24 FP32 fits from 13.97 s to 4.80 s. During the same sampled fits, local contractions took 5.61 s including path search, and least-squares solves took 0.65 s. At fixed `auto` settings, FP32 shortened the eight environment builds from 221.29 s to 31.08 s. The first-sweep FP32 and FP64 results agreed within 3.1 × 10⁻⁹ energy per spin. The shared SU state measured −0.205057 per spin. [SU energy reference](data/fu-profile-warm-reference.csv)

The two-sweep FP32 job took 225.52 s end to end, including SU warm-up, GPU setup, and both FP64 energy evaluations. With cached paths, the second sweep spent 20.12 s on fits, down from 87.93 s in the first. Its 31.34 s of environment construction accounted for 57% of sweep time.

Use `--peps-full-contract-optimize auto` or `auto-hq` in `spin-scale` or `spin-benchmark`. The Python solver accepts `full_update_contract_optimize` with the same values. These path searches run in the solver process. The profiling script can use Quimb's native presets for comparison or select the package's path search with `--serial-path-search`. With `--detail-gates`, it separately times the local contractions, path searches, and least-squares solves for the specified number of initial gates per sweep.

```sh
python research/scaling/profile_full_update.py --optimizer auto --energy-optimizer auto --serial-path-search --dtype float32 --energy-dtype float64 --sweeps 2 --measure-each-sweep --detail-gates 24 --output research/scaling/data/fu-profile-10x10-recheck.csv
```

## Reproduce

Install the package and the optional backends from the [main README](../../README.md). The Quimb and YASTN CUDA cases use CUDA-enabled PyTorch. The sampled NetKet sweep uses CPU JAX. Benchmark CSVs live in the [data directory](data/). [PyTorch installation](https://pytorch.org/get-started/locally/) · [NetKet installation](https://netket.readthedocs.io/en/stable/install.html)

```sh
spin-scale --output research/scaling/data/cpu-repeat.csv --stage size --sizes 2x2 3x2 3x3 3x4 4x4 4x5 4x6 6x6 6x8 8x8 10x10 --timeout-seconds 300
spin-scale --output research/scaling/data/mps-repeat.csv --stage tune --methods exact mps --tune-size 4x4 --tune-values 4 8 16 32 64
spin-scale --output research/scaling/data/cuda-repeat.csv --stage size --methods peps-cuda yastn-cuda --sizes 3x2 3x4 4x4 4x5 4x6 6x6 8x8 10x10 --timeout-seconds 300
spin-scale --output research/scaling/data/large-repeat.csv --stage size --methods mps tenpy --sizes 10x10 16x16 24x24 32x32 --timeout-seconds 300
spin-scale --output research/scaling/data/peps-repeat.csv --stage tune --methods exact peps --tune-size 3x4 --tune-values 2 3 4 6 8 --peps-steps-per-tau 16 --timeout-seconds 300
spin-scale --output research/scaling/data/quimb-300s-repeat.csv --stage size --methods peps peps-cuda --sizes 16x16 24x24 32x32 --timeout-seconds 300
spin-scale --output research/scaling/data/yastn-300s-repeat.csv --stage size --methods yastn yastn-cuda --sizes 2x2 3x3 3x4 4x6 --timeout-seconds 300
spin-scale --output research/scaling/data/quimb-d4-repeat.csv --stage size --methods peps peps-cuda --sizes 3x2 3x4 3x6 3x8 3x12 3x16 4x4 --peps-bond-dim 4 --timeout-seconds 300
spin-scale --output research/scaling/data/yastn-d4-repeat.csv --stage size --methods yastn yastn-cuda --sizes 2x2 3x2 --peps-bond-dim 4 --timeout-seconds 300
spin-scale --output research/scaling/data/peps-full-cuda-d2.csv --stage size --methods peps-full-cuda --peps-bond-dim 2 --sizes 2x2 3x2 3x3 3x4 4x4 4x6 --timeout-seconds 300
spin-scale --output research/scaling/data/peps-full-cuda-d4.csv --stage size --methods peps-full-cuda --peps-bond-dim 4 --sizes 2x2 3x2 3x4 --timeout-seconds 300
spin-scale --output research/scaling/data/peps-full-d4-four-sweeps.csv --stage size --methods peps-full peps-full-cuda --peps-bond-dim 4 --peps-steps-per-tau 1 --sizes 2x2 3x2 3x3 3x4 3x6 --order-max-sites 0 --memory-mib 8192 --device-memory-mib 8192 --timeout-seconds 300
spin-scale --output research/scaling/data/peps-full-d4-four-sweeps-long.csv --stage size --methods peps-full peps-full-cuda --peps-bond-dim 4 --peps-steps-per-tau 1 --sizes 3x8 --order-max-sites 0 --memory-mib 8192 --device-memory-mib 8192 --timeout-seconds 300
spin-scale --output research/scaling/data/peps-full-d4-four-sweeps-wide.csv --stage size --methods peps-full peps-full-cuda --peps-bond-dim 4 --peps-steps-per-tau 1 --sizes 4x4 --order-max-sites 0 --memory-mib 8192 --device-memory-mib 8192 --timeout-seconds 300
spin-scale --output research/scaling/data/peps-full-d4-one-sweep.csv --stage size --methods peps-full peps-full-cuda --peps-bond-dim 4 --peps-steps-per-tau 1 --peps-full-taus 0.3 --sizes 3x6 3x8 3x10 --order-max-sites 0 --memory-mib 8192 --device-memory-mib 8192 --timeout-seconds 300
spin-scale --output research/scaling/data/peps-full-cuda-d2-repeat.csv --stage size --methods peps-full-cuda --peps-bond-dim 2 --sizes 3x3 --repeats 2 --timeout-seconds 300
spin-scale --output research/scaling/data/peps-full-cuda-d2-small-repeats.csv --stage size --methods peps-full-cuda --peps-bond-dim 2 --sizes 2x2 3x2 --repeats 2 --timeout-seconds 300
spin-scale --output research/scaling/data/peps-full-cuda-d2-n20.csv --stage size --methods peps-full-cuda --peps-bond-dim 2 --sizes 4x5 --timeout-seconds 300
spin-scale --output research/scaling/data/peps-full-cuda-d2-n36.csv --stage size --methods peps-full-cuda --peps-bond-dim 2 --sizes 6x6 --timeout-seconds 300
spin-scale --output research/scaling/data/peps-full-cpu-d2.csv --stage size --methods peps-full --peps-bond-dim 2 --sizes 2x2 3x3 --timeout-seconds 300
spin-scale --output research/scaling/data/peps-full-cpu-d4.csv --stage size --methods peps-full --peps-bond-dim 4 --sizes 2x2 --timeout-seconds 300
spin-scale --output research/scaling/data/peps-su-cpu-d4-sizes.csv --stage size --methods peps --peps-bond-dim 4 --sizes 2x2 3x2 3x3 3x4 4x4 4x5 4x6 6x6 6x8 --order-max-sites 0 --memory-mib 8192 --timeout-seconds 300
spin-scale --output research/scaling/data/peps-su-cpu-d4-128-sweeps.csv --stage size --methods peps --peps-bond-dim 4 --peps-steps-per-tau 32 --sizes 2x2 3x2 3x3 3x4 4x4 4x5 4x6 3x6 3x8 3x12 3x16 --order-max-sites 0 --memory-mib 8192 --timeout-seconds 300
spin-scale --output research/scaling/data/peps-simple-full-cpu-sizes.csv --stage size --methods peps-simple-full --peps-bond-dim 2 --peps-steps-per-tau 1 --peps-full-taus 0.1 0.03 --peps-full-environment-bond-dim 16 --peps-full-fit-steps 1 --peps-full-environment-refresh group --sizes 2x2 3x2 3x3 4x4 4x5 4x6 5x6 6x8 8x10 --order-max-sites 0 --timeout-seconds 300
spin-scale --output research/scaling/data/step-times-simple-full.csv --stage size --time-steps --methods peps-simple-full --peps-steps-per-tau 1 --peps-full-taus 0.1 0.03 --peps-full-fit-steps 1 --peps-full-environment-refresh group --sizes 2x2 3x2 3x3 3x4 4x4 4x5 4x6 5x6 6x6 6x8 8x8 8x10 10x10 --order-max-sites 0
```

Use `spin-scale --help` to adjust the lattice ladder, bond dimensions or other tuning values, sweeps, CPU threads, and memory and timing budgets. `--repeats` records multiple launches for each case. With Matplotlib installed, `python research/scaling/plot.py` regenerates the figures and includes the local timing CSVs where available.
