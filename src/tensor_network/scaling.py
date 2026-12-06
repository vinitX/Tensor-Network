"""Run isolated Heisenberg size and solver-budget sweeps and write CSV results."""

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
from collections import defaultdict
from contextlib import suppress
from math import isfinite
from pathlib import Path
from statistics import median
from tempfile import TemporaryFile
from time import perf_counter, sleep

import psutil


DEFAULT_SIZES = ((3, 2), (3, 4), (4, 4), (4, 5), (4, 6), (6, 6), (6, 8), (8, 8), (8, 10), (10, 10))
PEPS_OPTIONS = {"bond_dim": 2, "boundary_bond_dim": 16, "steps_per_tau": 4}
SOLVER_OPTIONS = {
    "exact": {},
    "mps": {"bond_dims": (16,), "max_sweeps": 6},
    "tenpy": {"bond_dim": 16, "max_sweeps": 6, "max_trunc_err": 1.0},
    "peps": PEPS_OPTIONS,
    "peps-full": PEPS_OPTIONS,
    "peps-simple-full": {**PEPS_OPTIONS, "warmup_steps_per_tau": 16},
    "yastn": PEPS_OPTIONS,
    "netket-mc": {"alpha": 1, "iterations": 40, "n_samples": 512, "initialization": "marshall"},
    "peps-cuda": PEPS_OPTIONS,
    "peps-full-cuda": PEPS_OPTIONS,
    "peps-simple-full-cuda": {**PEPS_OPTIONS, "warmup_steps_per_tau": 16},
    "yastn-cuda": PEPS_OPTIONS,
}
TUNED_PEPS_OPTIONS = {
    "peps-simple-full": {
        "taus": (0.1,), "steps_per_tau": 48,
        "warmup_energy_tolerance": 0.002, "full_update_max_energy_increase": 0.0002,
        "full_update_fit_steps": 2, "full_update_environment_refresh": "group",
    },
    "yastn": {"taus": (0.15,), "steps_per_tau": 8},
}
ADAPTIVE_PEPS_OPTIONS = {
    "peps-simple-full": {
        **TUNED_PEPS_OPTIONS["peps-simple-full"],
        "warmup_taus": (0.1, 0.05, 0.025),
        "warmup_energy_tolerance": 0.004, "warmup_min_sweeps": 10,
    },
    "yastn": {"taus": (0.15, 0.075, 0.0375), "steps_per_tau": 20, "energy_tolerance": 0.0015},
}
PEPS_SCHEDULES = {"tuned": TUNED_PEPS_OPTIONS, "adaptive": ADAPTIVE_PEPS_OPTIONS}
TUNING = {
    "mps": ((4, 4), "bond_dims", (4, 8, 16, 32, 64, 128, 256)),
    "tenpy": ((4, 4), "bond_dim", (4, 8, 16, 32, 64, 128, 256)),
    "peps": ((3, 4), "bond_dim", (1, 2, 3, 4)),
    "peps-full": ((3, 2), "bond_dim", (2, 3, 4)),
    "peps-simple-full": ((3, 2), "bond_dim", (2, 4, 6)),
    "yastn": ((3, 2), "bond_dim", (2, 3, 4)),
    "netket-mc": ((3, 2), "n_samples", (256, 512, 2048)),
    "peps-cuda": ((3, 4), "bond_dim", (1, 2, 3, 4)),
    "peps-full-cuda": ((3, 2), "bond_dim", (2, 3, 4)),
    "peps-simple-full-cuda": ((3, 2), "bond_dim", (2, 4, 6)),
    "yastn-cuda": ((3, 2), "bond_dim", (2, 3, 4)),
}
CPU_METHODS = tuple(method for method in SOLVER_OPTIONS if not method.endswith("-cuda"))
FIELDS = (
    "stage", "method", "rows", "cols", "n_sites", "j1", "j2", "seed", "repeat", "options",
    "threads", "timeout_seconds", "memory_mib", "device_memory_mib", "status", "detail",
    "wall_seconds", "solver_seconds", "solve_wall_seconds", "order_seconds", "peak_rss_mib",
    "step_times", "update_seconds_estimate", "retained_sweeps", "energy_checkpoints",
    "peak_device_memory_mib", "failed_phase",
    "actual_bond_dim", "parameters", "converged", "energy_per_site", "energy_se_per_site", "neel_m2",
    "ed_energy_per_site", "energy_error_per_site", "ed_neel_m2", "neel_m2_error", "order_status",
    "platform", "python_version",
)


def _shape(value: str) -> tuple[int, int]:
    try:
        rows, cols = map(int, value.lower().split("x"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("use ROWSxCOLS (for example 4x6)") from error
    if min(rows, cols) < 2:
        raise argparse.ArgumentTypeError("each lattice dimension must be at least two")
    return rows, cols


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _tuned_peps_sweeps(method: str, n_sites: int) -> int:
    if method == "yastn" and n_sites <= 16:
        return 48
    if method == "peps-simple-full" and n_sites == 6:
        return 120
    return TUNED_PEPS_OPTIONS[method]["steps_per_tau"]


def _cases(args):
    methods = tuple(dict.fromkeys(args.methods))
    sizes = tuple(sorted(dict.fromkeys(args.sizes), key=lambda shape: shape[0] * shape[1]))
    tune_sizes = {
        method: args.tune_size or TUNING[method][0] for method in methods if method in TUNING
    }
    if "exact" in methods:
        references = list(sizes) if args.stage != "tune" else []
        if args.stage != "size":
            references.extend(tune_sizes.values())
        if not references:
            references = list(sizes)
        for rows, cols in sorted(set(references), key=lambda shape: (shape[0] * shape[1], shape)):
            yield "size", "exact", rows, cols, {"max_sites": args.exact_max_sites}

    for method in methods:
        if method == "exact":
            continue
        base_method = method.removesuffix("-cuda")
        schedule = PEPS_SCHEDULES.get(args.peps_schedule, {}).get(base_method)
        options = SOLVER_OPTIONS[method].copy()
        if schedule is not None:
            options.update(schedule)
        for key in ("steps_per_tau", "warmup_steps_per_tau", "max_sweeps", "iterations"):
            override = getattr(args, key)
            if key in options and override is not None:
                options[key] = override
        if method.startswith("peps") and method.endswith("-cuda"):
            options["precision"] = args.cuda_precision
        if args.peps_bond_dim is not None and "boundary_bond_dim" in options:
            options["bond_dim"] = args.peps_bond_dim
        if base_method in ("peps-full", "peps-simple-full"):
            for key, value in (
                ("taus", args.peps_full_taus),
                ("full_update_fit_steps", args.peps_full_fit_steps),
                ("full_update_contract_optimize", args.peps_full_contract_optimize),
                ("full_update_max_energy_increase", args.peps_full_max_energy_increase),
                ("full_update_environment_bond_dim", args.peps_full_environment_bond_dim),
                ("full_update_environment_refresh", args.peps_full_environment_refresh),
            ):
                if value is not None:
                    options[key] = value
        if base_method == "yastn":
            if args.peps_ntu_taus is not None:
                options["taus"] = args.peps_ntu_taus
            if args.peps_ntu_regularized_fit:
                options["regularized_fit"] = True
            if args.peps_ntu_energy_tolerance is not None:
                options["energy_tolerance"] = args.peps_ntu_energy_tolerance
        if base_method == "peps-simple-full":
            for key, value in (
                ("warmup_taus", args.peps_warmup_taus),
                ("warmup_energy_tolerance", args.peps_warmup_energy_tolerance),
                ("warmup_min_sweeps", args.peps_warmup_min_sweeps),
            ):
                if value is not None:
                    options[key] = value
        if method == "netket-mc":
            for key, value in (
                ("n_samples", args.netket_samples),
                ("measurement_samples", args.netket_measurement_samples),
                ("chunk_size", args.netket_chunk_size),
                ("initialization", args.netket_initialization),
            ):
                if value is not None:
                    options[key] = value
        if args.stage != "tune":
            for rows, cols in sizes:
                size_options = options
                if schedule is not None and options["bond_dim"] == 2 and args.steps_per_tau is None and (
                    args.peps_schedule == "tuned" or base_method == "peps-simple-full"
                ):
                    size_options = {**options, "steps_per_tau": _tuned_peps_sweeps(base_method, rows * cols)}
                yield "size", method, rows, cols, size_options
        if args.stage != "size":
            rows, cols = tune_sizes[method]
            _, key, defaults = TUNING[method]
            for value in sorted(set(args.tune_values or defaults)):
                yield "tune", method, rows, cols, {**options, key: (value,) if key == "bond_dims" else value}


def _worker_events(stream):
    stream.seek(0)
    for line in stream:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and "phase" in event:
            yield event


def _tree_rss_mib(process: psutil.Process) -> float:
    resident_bytes = 0
    for member in (process, *process.children(recursive=True)):
        with suppress(psutil.NoSuchProcess):
            resident_bytes += member.memory_info().rss
    return resident_bytes / 2**20


def _run_case(case, args, environment):
    start = perf_counter()
    peak_rss = 0.0
    limit_status = None
    with TemporaryFile(mode="w+t", encoding="utf-8", errors="replace") as output, TemporaryFile(
        mode="w+t", encoding="utf-8", errors="replace"
    ) as errors:
        command = [sys.executable, "-B", "-m", "tensor_network._scaling_worker", json.dumps(case)]
        with subprocess.Popen(command, stdout=output, stderr=errors, env=environment) as process:
            monitor = None
            try:
                monitor = psutil.Process(process.pid)
                while process.poll() is None:
                    peak_rss = max(peak_rss, _tree_rss_mib(monitor))
                    if peak_rss > args.memory_mib:
                        limit_status = "memory_limit"
                        break
                    if perf_counter() - start >= args.timeout_seconds:
                        limit_status = "timeout"
                        break
                    sleep(0.1)
            except psutil.NoSuchProcess:
                pass
            except psutil.AccessDenied:
                limit_status = "monitor_unavailable"
            finally:
                if process.poll() is None:
                    if monitor is not None:
                        with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                            for child in reversed(monitor.children(recursive=True)):
                                with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                                    child.kill()
                    process.kill()
                process.wait()

        row = {"wall_seconds": perf_counter() - start, "peak_rss_mib": peak_rss}
        measurement = "skipped_size" if not case["measure_order"] else "incomplete"
        status = "ok" if process.returncode == 0 else "error"
        detail = ""
        step_times = defaultdict(list)
        for event in _worker_events(output):
            phase = event.pop("phase")
            if phase == "step":
                step_times[event["step_phase"]].append(event["step_seconds"])
            elif phase == "error":
                status = event["status"]
                detail = event.get("detail", "")
                row["failed_phase"] = event.get("failed_phase")
            else:
                row.update(event)
                if phase == "order":
                    measurement = "ok"
        if step_times:
            row["step_times"] = json.dumps(step_times)
            row["update_seconds_estimate"] = sum(len(times) * median(times) for times in step_times.values())
        if limit_status:
            status = limit_status
            if "energy_per_site" not in row:
                row["failed_phase"] = "solve"
            else:
                row["failed_phase"] = "order" if measurement == "incomplete" else "finalize"
            detail = {
                "memory_limit": f"worker exceeded {args.memory_mib} MiB RSS",
                "timeout": f"worker exceeded {args.timeout_seconds:g} s",
                "monitor_unavailable": "worker RSS could not be measured",
            }[status]
        if status == "ok" and "energy_per_site" not in row:
            status, detail = "error", "worker exited without an energy result"
            row["failed_phase"] = "solve"
        if status != "ok" and not detail:
            errors.seek(0)
            lines = errors.read().splitlines()
            detail = lines[-1] if lines else f"worker exit code {process.returncode}"
    return {**row, "status": status, "detail": detail, "order_status": measurement}


def _environment(threads: int) -> dict[str, str]:
    environment = os.environ.copy()
    for name in (
        "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
        "QUIMB_NUM_THREAD_WORKERS", "RAYON_NUM_THREADS",
    ):
        environment[name] = str(threads)
    environment["JAX_PLATFORMS"] = "cpu"
    if threads == 1:
        environment.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
    environment["PYTHONIOENCODING"] = "utf-8"
    return environment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="new CSV file for all attempted cases")
    parser.add_argument("--methods", nargs="+", choices=tuple(SOLVER_OPTIONS), default=CPU_METHODS)
    parser.add_argument("--sizes", nargs="+", type=_shape, default=DEFAULT_SIZES)
    parser.add_argument("--stage", choices=("size", "tune", "both"), default="both")
    parser.add_argument("--tune-size", type=_shape, help="override the parameter-sweep lattice")
    parser.add_argument("--tune-values", nargs="+", type=_positive_int, help="override values for one tunable method")
    parser.add_argument("--mps-max-sweeps", type=_positive_int, dest="max_sweeps")
    parser.add_argument("--peps-bond-dim", type=_positive_int, help="PEPS bond cap for the size sweep")
    parser.add_argument(
        "--peps-schedule", choices=tuple(PEPS_SCHEDULES),
        help="use the measured tuned schedule or try energy-adaptive SU and NTU time steps",
    )
    parser.add_argument("--peps-steps-per-tau", type=_positive_int, dest="steps_per_tau")
    parser.add_argument(
        "--peps-warmup-steps-per-tau", type=_positive_int, dest="warmup_steps_per_tau",
        help="Simple Update sweeps per time step for peps-simple-full",
    )
    parser.add_argument("--peps-warmup-taus", type=float, nargs="+", help="Simple Update warm-up time steps")
    parser.add_argument("--peps-warmup-energy-tolerance", type=float, help="SU plateau tolerance per spin")
    parser.add_argument("--peps-warmup-min-sweeps", type=_positive_int, help="minimum SU sweeps before FU handoff")
    parser.add_argument("--peps-full-taus", type=float, nargs="+", help="Full Update imaginary time steps")
    parser.add_argument("--peps-ntu-taus", type=float, nargs="+", help="YASTN NTU imaginary time steps")
    parser.add_argument("--peps-ntu-energy-tolerance", type=float, help="NTU plateau tolerance per spin per sweep")
    parser.add_argument(
        "--peps-ntu-regularized-fit", action="store_true",
        help="use YASTN metric regularization and a larger local fit budget",
    )
    parser.add_argument("--peps-full-fit-steps", type=_positive_int, help="Full Update fit iterations per gate")
    parser.add_argument("--peps-full-contract-optimize", choices=("greedy", "auto", "auto-hq"))
    parser.add_argument(
        "--peps-full-max-energy-increase", type=float,
        help="roll back a Full Update block when energy per spin rises by more than this amount",
    )
    parser.add_argument("--peps-full-environment-bond-dim", type=_positive_int)
    parser.add_argument("--peps-full-environment-refresh", choices=("term", "group"))
    parser.add_argument("--netket-iterations", type=_positive_int, dest="iterations")
    parser.add_argument("--netket-samples", type=_positive_int, help="NetKet samples per training update")
    parser.add_argument("--netket-measurement-samples", type=_positive_int, help="NetKet samples for final measurements")
    parser.add_argument("--netket-chunk-size", type=_positive_int, help="maximum NetKet samples evaluated together")
    parser.add_argument("--netket-initialization", choices=("random", "marshall"))
    parser.add_argument("--j1", type=float, default=1.0)
    parser.add_argument("--j2", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeats", type=_positive_int, default=1)
    parser.add_argument("--threads", type=_positive_int, default=1)
    parser.add_argument(
        "--timeout-seconds", type=float, default=300.0,
        help="wall time limit per case in seconds (default: %(default)g)",
    )
    parser.add_argument("--memory-mib", type=_positive_int, default=4096)
    parser.add_argument("--device-memory-mib", type=_positive_int, default=4096)
    parser.add_argument("--cuda-precision", choices=("float64", "float32"), default="float64", help="Quimb CUDA precision")
    parser.add_argument("--order-max-sites", type=int, default=16, help="0 skips all order measurements")
    parser.add_argument("--time-steps", action="store_true", help="record individual sweep or update times")
    parser.add_argument("--exact-max-sites", type=_positive_int, default=20)
    args = parser.parse_args(argv)
    if not isfinite(args.timeout_seconds) or args.timeout_seconds <= 0:
        parser.error("--timeout-seconds must be finite and positive")
    if not (isfinite(args.j1) and isfinite(args.j2)) or (args.j1 == 0 and args.j2 == 0):
        parser.error("use finite couplings with at least one nonzero exchange")
    if args.seed < 0 or args.order_max_sites < 0:
        parser.error("--seed and --order-max-sites must be nonnegative")
    if args.tune_values and len(set(args.methods) & TUNING.keys()) != 1:
        parser.error("--tune-values requires exactly one tunable method (ED may also be selected)")

    environment = _environment(args.threads)
    references = {}
    stopped = {}
    metadata = {
        "threads": args.threads, "timeout_seconds": args.timeout_seconds, "memory_mib": args.memory_mib,
        "platform": platform.platform(), "python_version": platform.python_version(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        stream = args.output.open("x", encoding="utf-8", newline="")
    except OSError as error:
        parser.error(str(error))
    with stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for stage, method, rows, cols, options in _cases(args):
            n_sites = rows * cols
            case = dict(
                method=method, rows=rows, cols=cols, j1=args.j1, j2=args.j2, seed=args.seed,
                options=options, measure_order=n_sites <= args.order_max_sites,
                device_memory_mib=args.device_memory_mib if method.endswith("-cuda") else None,
                time_steps=args.time_steps,
            )
            for repeat in range(1, args.repeats + 1):
                stop_key = (stage, method)
                if n_sites > options.get("max_sites", n_sites):
                    result = {"status": "site_limit", "detail": f"configured maximum is {options['max_sites']} sites"}
                elif stop_key in stopped:
                    result = {"status": "not_run", "detail": stopped[stop_key]}
                else:
                    result = _run_case(case, args, environment)
                    status = result["status"]
                    if status == "unavailable" or (
                        status in ("memory_limit", "out_of_memory", "timeout", "monitor_unavailable")
                        and "energy_per_site" not in result
                    ):
                        stopped[stop_key] = f"earlier {rows}x{cols} case ended with {status}"
                if method == "exact" and "energy_per_site" in result:
                    previous_order = references.get((rows, cols), (None, None))[1]
                    references[(rows, cols)] = (result["energy_per_site"], result.get("neel_m2", previous_order))
                reference = references.get((rows, cols))
                if reference and "energy_per_site" in result:
                    result["ed_energy_per_site"], result["ed_neel_m2"] = reference
                    result["energy_error_per_site"] = result["energy_per_site"] - reference[0]
                    if reference[1] is not None and "neel_m2" in result:
                        result["neel_m2_error"] = result["neel_m2"] - reference[1]
                row = {key: value for key, value in case.items() if key not in ("measure_order", "time_steps")}
                row.update(metadata, stage=stage, n_sites=n_sites, repeat=repeat, options=json.dumps(options))
                writer.writerow({**row, **result})
                stream.flush()
                seconds = f" in {result['solver_seconds']:.2f} s" if "solver_seconds" in result else ""
                print(f"{stage} {method} {rows}x{cols} {options} {result['status']}{seconds}", flush=True)
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
