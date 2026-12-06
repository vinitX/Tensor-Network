"""Compare ground-state solvers on finite Heisenberg and toric-code lattices."""

import argparse
from math import pi
from time import perf_counter

from .comparison import solve_netket, solve_qiskit
from .external_tn import solve_tenpy, solve_yastn
from .models import Heisenberg2D
from .observables import magnetic_orders_squared
from .peps import solve_peps
from .peps_measurement import PEPS_CONTRACTIONS, PEPSEnergyMeasurement, measure_peps_energy
from .result import GroundStateResult
from .solvers import solve_exact, solve_mps
from .toric import ToricCode2D

QUIMB_PEPS_CPU_METHODS = ("peps", "peps-full", "peps-simple-full")
QUIMB_PEPS_METHODS = (*QUIMB_PEPS_CPU_METHODS, *(f"{method}-cuda" for method in QUIMB_PEPS_CPU_METHODS))
HEISENBERG_METHODS = (
    "exact", "mps", *QUIMB_PEPS_METHODS, "tenpy", "yastn", "yastn-cuda", "netket", "qiskit"
)
TORIC_METHODS = ("stabilizer", "exact", "mps")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("heisenberg", "toric-code"), default="heisenberg")
    parser.add_argument("--rows", type=int, default=2)
    parser.add_argument("--cols", type=int, default=2)
    parser.add_argument("--j1", type=float, help="Heisenberg nearest-neighbor coupling (default 1)")
    parser.add_argument("--j2", type=float, help="Heisenberg diagonal coupling (default 0)")
    parser.add_argument("--j-star", type=float, help="toric-code star coupling (default 1)")
    parser.add_argument("--j-plaquette", type=float, help="toric-code plaquette coupling (default 1)")
    parser.add_argument("--methods", nargs="+", choices=(*HEISENBERG_METHODS, "stabilizer"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--exact-max-sites", type=int, default=16)
    parser.add_argument("--mps-order", choices=("row-major", "snake"), default="snake")
    parser.add_argument(
        "--mps-bond-dims", type=int, nargs="+", default=(8, 16, 32),
        help="Quimb bond-dimension schedule. TeNPy uses the final value as its cap.",
    )
    parser.add_argument("--mps-max-sweeps", type=int, default=12)
    parser.add_argument("--peps-bond-dim", type=int, default=2)
    parser.add_argument("--peps-boundary-bond-dim", type=int, default=16)
    parser.add_argument("--peps-steps-per-tau", type=int, default=20)
    parser.add_argument("--peps-cuda-precision", choices=("float64", "float32"), default="float64")
    parser.add_argument("--peps-full-steps-per-tau", type=int, default=4)
    parser.add_argument("--peps-full-environment-bond-dim", type=int, default=16)
    parser.add_argument("--peps-full-environment-refresh", choices=("term", "group"), default="term")
    parser.add_argument("--peps-full-fit-steps", type=int, default=4)
    parser.add_argument("--peps-full-contract-optimize", choices=("greedy", "auto", "auto-hq"), default="greedy")
    parser.add_argument(
        "--peps-warmup-steps-per-tau", type=int, default=16,
        help="Simple Update sweeps per time step for peps-simple-full",
    )
    parser.add_argument(
        "--peps-contractions", nargs="+", choices=PEPS_CONTRACTIONS,
        help="remeasure final Quimb PEPS states without retraining",
    )
    parser.add_argument("--peps-bp-max-iterations", type=int, default=200)
    parser.add_argument("--peps-bp-cluster-radius", type=int, default=0)
    parser.add_argument("--yastn-steps-per-tau", type=int, default=6)
    parser.add_argument("--netket-iterations", type=int, default=100)
    parser.add_argument("--netket-samples", type=int, help="Monte Carlo samples per training update")
    parser.add_argument("--netket-measurement-samples", type=int, help="Monte Carlo samples for final measurements")
    parser.add_argument("--netket-chunk-size", type=int, help="maximum NetKet samples evaluated together")
    parser.add_argument("--netket-initialization", choices=("random", "marshall"), default="random")
    parser.add_argument("--qiskit-reps", type=int, default=2)
    parser.add_argument("--qiskit-max-iterations", type=int, default=100)
    parser.add_argument("--magnetic-order", action="store_true", help="measure Neel and stripe order")
    args = parser.parse_args(argv)

    try:
        is_toric = args.model == "toric-code"
        if is_toric:
            if args.j1 is not None or args.j2 is not None or args.magnetic_order:
                parser.error("--j1, --j2, and --magnetic-order require the Heisenberg model.")
            model = ToricCode2D(
                args.rows, args.cols,
                j_star=1.0 if args.j_star is None else args.j_star,
                j_plaquette=1.0 if args.j_plaquette is None else args.j_plaquette,
            )
            supported = TORIC_METHODS
            default = TORIC_METHODS
            heading = (
                f"{model.rows} x {model.cols} toric code ({model.n_sites} edge qubits), "
                f"J_star={model.j_star:g}, J_plaquette={model.j_plaquette:g}"
            )
        else:
            if args.j_star is not None or args.j_plaquette is not None:
                parser.error("--j-star and --j-plaquette require --model toric-code.")
            model = Heisenberg2D(
                args.rows, args.cols,
                j1=1.0 if args.j1 is None else args.j1,
                j2=0.0 if args.j2 is None else args.j2,
            )
            supported = HEISENBERG_METHODS
            default = ("exact", "mps", "peps")
            heading = f"{model.rows} x {model.cols} open lattice, J1={model.j1:g}, J2={model.j2:g}"
        methods = tuple(dict.fromkeys(args.methods or default))
        for method in methods:
            if method not in supported:
                parser.error(f"{method} is unavailable for {args.model}. Choose from {', '.join(supported)}.")
        if "exact" in methods and model.n_sites > args.exact_max_sites:
            alternatives = "stabilizer mps" if is_toric else "mps peps"
            parser.error(f"lattice exceeds the ED site limit. Use --methods {alternatives} to omit ED.")
        peps_methods = tuple(method for method in methods if method in QUIMB_PEPS_METHODS)
        if (peps_methods or {"yastn", "yastn-cuda"}.intersection(methods)) and min(model.rows, model.cols) < 2:
            parser.error("PEPS requires at least 2 rows and 2 columns. Use --methods exact mps for chains.")
        contraction_methods = tuple(dict.fromkeys(args.peps_contractions or ()))
        if contraction_methods and not peps_methods:
            parser.error("--peps-contractions requires a Quimb PEPS method in --methods.")
        if "exact" in contraction_methods and model.n_sites > args.exact_max_sites:
            parser.error("lattice exceeds the exact PEPS contraction site limit.")

        mps_options = {"order": args.mps_order, "max_sweeps": args.mps_max_sweeps}
        peps_options = {
            "bond_dim": args.peps_bond_dim,
            "boundary_bond_dim": args.peps_boundary_bond_dim,
            "steps_per_tau": args.peps_steps_per_tau,
        }
        full_peps_options = {
            **peps_options,
            "steps_per_tau": args.peps_full_steps_per_tau,
            "full_update_environment_bond_dim": args.peps_full_environment_bond_dim,
            "full_update_environment_refresh": args.peps_full_environment_refresh,
            "full_update_fit_steps": args.peps_full_fit_steps,
            "full_update_contract_optimize": args.peps_full_contract_optimize,
        }
        solvers = {
            "exact": (solve_exact, {"max_sites": args.exact_max_sites}),
            "mps": (solve_mps, {**mps_options, "bond_dims": args.mps_bond_dims}),
            "peps": (solve_peps, peps_options),
            "peps-full": (solve_peps, {**full_peps_options, "update": "full"}),
            "peps-simple-full": (
                solve_peps,
                {
                    **full_peps_options,
                    "update": "simple-full",
                    "warmup_steps_per_tau": args.peps_warmup_steps_per_tau,
                },
            ),
            "tenpy": (solve_tenpy, {**mps_options, "bond_dim": args.mps_bond_dims[-1]}),
            "yastn": (solve_yastn, {**peps_options, "steps_per_tau": args.yastn_steps_per_tau}),
            "yastn-cuda": (
                solve_yastn, {**peps_options, "steps_per_tau": args.yastn_steps_per_tau, "device": "cuda"}
            ),
            "netket": (
                solve_netket,
                {
                    "iterations": args.netket_iterations,
                    "n_samples": args.netket_samples,
                    "measurement_samples": args.netket_measurement_samples,
                    "chunk_size": args.netket_chunk_size,
                    "initialization": args.netket_initialization,
                },
            ),
            "qiskit": (
                solve_qiskit, {"reps": args.qiskit_reps, "max_iterations": args.qiskit_max_iterations}
            ),
        }
        for method in QUIMB_PEPS_CPU_METHODS:
            solver, options = solvers[method]
            solvers[f"{method}-cuda"] = (
                solver, {**options, "device": "cuda", "cuda_precision": args.peps_cuda_precision},
            )
        results = {}
        stabilizer = None
        for method in methods:
            if method == "stabilizer":
                start = perf_counter()
                stabilizer = model.stabilizer_reference()
                results[method] = GroundStateResult(
                    method=method,
                    energy=stabilizer.ground_energy,
                    n_sites=model.n_sites,
                    elapsed_seconds=perf_counter() - start,
                    state=None,
                    site_order=model.sites,
                    converged=True,
                )
            else:
                solver, options = solvers[method]
                results[method] = solver(model, seed=args.seed, **options)
        magnetic_orders = {}
        if args.magnetic_order:
            magnetic_orders = {
                method: magnetic_orders_squared(
                    result, ((pi, pi), (pi, 0.0), (0.0, pi)),
                    boundary_bond_dim=args.peps_boundary_bond_dim,
                )
                for method, result in results.items()
            }
        contractions = {}
        if contraction_methods:
            contractions = {
                method: {
                    name: measure_peps_energy(
                        model, results[method].state, contraction=name,
                        boundary_bond_dim=args.peps_boundary_bond_dim,
                        exact_max_sites=args.exact_max_sites,
                        bp_max_iterations=args.peps_bp_max_iterations,
                        bp_cluster_radius=args.peps_bp_cluster_radius,
                    )
                    for name in contraction_methods
                }
                for method in peps_methods
            }
    except (ValueError, ImportError, FloatingPointError) as error:
        parser.error(str(error))

    print(heading)
    if stabilizer is not None:
        print(
            f"Stabilizer reference with ground degeneracy {stabilizer.ground_degeneracy} "
            f"and gap {stabilizer.gap:g}"
        )
    reference = results.get("stabilizer") or results.get("exact")
    delta_label = {"stabilizer": "Delta/site vs stab.", "exact": "Delta/site vs ED"}
    delta_label = delta_label[reference.method] if reference is not None else "Delta/site"
    show_error = any(result.energy_standard_error is not None for result in results.values())
    header = (
        f"{'Method':<10} {'Energy':>15} {'Energy/site':>15} "
        f"{delta_label:>20} {'Seconds':>10} {'Converged':>10}"
    )
    if show_error:
        header += f" {'SE/site':>12}"
    if args.magnetic_order:
        header += f" {'m2(pi,pi)':>12} {'m2(pi,0)':>12} {'m2(0,pi)':>12}"
    print(header)
    for result in results.values():
        delta = "-"
        if reference is not None:
            delta = f"{result.energy_per_site - reference.energy_per_site:+.6g}"
        converged = {True: "yes", False: "no", None: "-"}[result.converged]
        line = (
            f"{result.method:<10} {result.energy:15.9f} {result.energy_per_site:15.9f} "
            f"{delta:>20} {result.elapsed_seconds:10.3f} {converged:>10}"
        )
        if show_error:
            se_per_site = "-"
            if result.energy_standard_error is not None:
                se_per_site = f"{result.energy_standard_error / result.n_sites:.6g}"
            line += f" {se_per_site:>12}"
        if args.magnetic_order:
            orders = magnetic_orders[result.method]
            line += "".join(f" {order:12.6f}" for order in orders)
        print(line)
    if contractions:
        _print_peps_contractions(contractions)
    return 0


def _print_peps_contractions(contractions: dict[str, dict[str, PEPSEnergyMeasurement]]) -> None:
    print("\nFixed-state PEPS contractions")
    print(
        f"{'Optimizer':<10} {'Contraction':<20} {'Energy/site':>15} "
        f"{'Delta/site vs exact':>20} {'Seconds':>10} {'BP iterations':>14} "
        f"{'BP residual':>12} {'BP converged':>13}"
    )
    for method, measurements in contractions.items():
        exact = measurements.get("exact")
        for measurement in measurements.values():
            delta = "-"
            if exact is not None:
                delta = f"{measurement.energy_per_site - exact.energy_per_site:+.6g}"
            iterations = "-" if measurement.bp_iterations is None else str(measurement.bp_iterations)
            residual = "-" if measurement.bp_residual is None else f"{measurement.bp_residual:.3g}"
            converged = {True: "yes", False: "no", None: "-"}[measurement.bp_converged]
            print(
                f"{method:<10} {measurement.contraction:<20} {measurement.energy_per_site:15.9f} "
                f"{delta:>20} {measurement.elapsed_seconds:10.3f} {iterations:>14} "
                f"{residual:>12} {converged:>13}"
            )


if __name__ == "__main__":
    raise SystemExit(main())
