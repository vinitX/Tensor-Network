"""Command line benchmark for the finite J1-J2 spin model."""

import argparse
from math import pi

from .models import Heisenberg2D
from .observables import magnetic_order_squared
from .peps import solve_peps
from .solvers import solve_exact, solve_mps


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=2)
    parser.add_argument("--cols", type=int, default=2)
    parser.add_argument("--j1", type=float, default=1.0)
    parser.add_argument("--j2", type=float, default=0.0)
    parser.add_argument(
        "--methods", nargs="+", choices=("exact", "mps", "peps"),
        default=("exact", "mps", "peps"),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--exact-max-sites", type=int, default=16)
    parser.add_argument("--mps-order", choices=("row-major", "snake"), default="snake")
    parser.add_argument("--mps-bond-dims", type=int, nargs="+", default=(8, 16, 32))
    parser.add_argument("--mps-max-sweeps", type=int, default=12)
    parser.add_argument("--peps-bond-dim", type=int, default=2)
    parser.add_argument("--peps-boundary-bond-dim", type=int, default=16)
    parser.add_argument("--peps-steps-per-tau", type=int, default=20)
    parser.add_argument("--magnetic-order", action="store_true", help="measure Neel and stripe order")
    args = parser.parse_args(argv)

    try:
        model = Heisenberg2D(args.rows, args.cols, j1=args.j1, j2=args.j2)
        methods = tuple(dict.fromkeys(args.methods))
        if "exact" in methods and model.n_sites > args.exact_max_sites:
            parser.error("lattice exceeds the ED site limit. Use --methods mps peps to omit ED.")
        if "peps" in methods and min(model.rows, model.cols) < 2:
            parser.error(
                "PEPS requires at least 2 rows and 2 columns. Use --methods exact mps for chains."
            )

        results = {}
        for method in methods:
            if method == "exact":
                results[method] = solve_exact(model, max_sites=args.exact_max_sites, seed=args.seed)
            elif method == "mps":
                results[method] = solve_mps(
                    model, bond_dims=args.mps_bond_dims, max_sweeps=args.mps_max_sweeps,
                    order=args.mps_order, seed=args.seed,
                )
            else:
                results[method] = solve_peps(
                    model, bond_dim=args.peps_bond_dim,
                    boundary_bond_dim=args.peps_boundary_bond_dim,
                    steps_per_tau=args.peps_steps_per_tau, seed=args.seed,
                )
    except ValueError as error:
        parser.error(str(error))

    print(f"{model.rows} x {model.cols} open lattice, J1={model.j1:g}, J2={model.j2:g}")
    header = (
        f"{'Method':<8} {'Energy':>15} {'Energy/site':>15} "
        f"{'Delta/site vs ED':>17} {'Seconds':>10} {'Converged':>10}"
    )
    if args.magnetic_order:
        header += f" {'m2(pi,pi)':>12} {'m2(pi,0)':>12} {'m2(0,pi)':>12}"
    print(header)
    reference = results.get("exact")
    for result in results.values():
        delta = "-"
        if reference is not None:
            delta = f"{result.energy_per_site - reference.energy_per_site:+.6g}"
        converged = {True: "yes", False: "no", None: "-"}[result.converged]
        line = (
            f"{result.method:<8} {result.energy:15.9f} {result.energy_per_site:15.9f} "
            f"{delta:>17} {result.elapsed_seconds:10.3f} {converged:>10}"
        )
        if args.magnetic_order:
            for wavevector in ((pi, pi), (pi, 0.0), (0.0, pi)):
                order = magnetic_order_squared(
                    result, wavevector, boundary_bond_dim=args.peps_boundary_bond_dim
                )
                line += f" {order:12.6f}"
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
