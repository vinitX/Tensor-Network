"""Compare energy-monitored PEPS handoffs on open J1-J2 lattices."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from quimb.tensor import PEPS

from tensor_network import Heisenberg2D, magnetic_order_squared, solve_exact
from tensor_network.peps import _DEFAULT_TAUS, _make_simple_update
from tensor_network.peps_full import _make_full_update
from tensor_network.peps_measurement import _boundary_expectation
from tensor_network.result import GroundStateResult


SU_BLOCK = 4
SU_TOL = 2e-3
FU_BLOCK = 2
FU_TOL = 2e-4
FU_TAUS = (0.1, 0.03, 0.01)
PATIENCE = 2
FIELDS = (
    "rows", "cols", "bond_dim", "fit_steps", "fu_budget_seconds",
    "seed", "handoff", "phase", "su_sweeps", "refinement_sweeps", "tau",
    "energy_per_spin", "energy_check_chi32", "energy_error", "neel_m2", "neel_m2_error",
    "variance_per_spin", "trial_seconds", "fu_seconds", "stop",
)


def compare(model, seed, handoff, bond_dim, fu_budget, fit_steps, record):
    ham = model.peps_hamiltonian()
    exact_readout = model.n_sites <= 12
    if exact_readout:
        matrix = model.sparse_hamiltonian()
        ed = solve_exact(model)
        ed_order = magnetic_order_squared(ed)
    start = perf_counter()
    fu_started = None

    def measure(state, phase, tau, stop=""):
        row = {
            "rows": model.rows, "cols": model.cols, "bond_dim": bond_dim,
            "fit_steps": fit_steps, "fu_budget_seconds": fu_budget,
            "seed": seed, "handoff": handoff, "phase": phase, "su_sweeps": su_sweeps,
            "refinement_sweeps": refinement_sweeps, "tau": tau, "stop": stop,
        }
        if exact_readout:
            vector = np.asarray(state.to_dense(optimize="greedy")).reshape(-1)
            vector = vector / np.linalg.norm(vector)
            applied = matrix @ vector
            energy = float(np.vdot(vector, applied).real)
            result = GroundStateResult("exact", energy, model.n_sites, 0, vector, model.sites)
            order = magnetic_order_squared(result)
            energy_per_spin = result.energy_per_site
            row.update(
                energy_error=energy_per_spin - ed.energy_per_site,
                neel_m2=order, neel_m2_error=abs(order - ed_order),
                variance_per_spin=np.linalg.norm(applied - energy * vector)**2 / model.n_sites,
            )
        else:
            energy_per_spin = float(_boundary_expectation(state, ham.terms, 16)) / model.n_sites
            if phase in ("handoff", "fu_stage", "fu_final") or stop == "matched":
                row["energy_check_chi32"] = float(_boundary_expectation(state, ham.terms, 32)) / model.n_sites
        elapsed = perf_counter()
        row.update(
            energy_per_spin=energy_per_spin, trial_seconds=elapsed - start,
            fu_seconds=elapsed - fu_started if fu_started is not None else "",
        )
        record(row)
        return energy_per_spin

    initial = PEPS.rand(model.rows, model.cols, bond_dim=bond_dim, seed=seed)
    su = _make_simple_update(initial, ham, bond_dim=bond_dim)
    su_sweeps = refinement_sweeps = 0
    previous = measure(su.state, "su", None)
    stable = 0
    last_tau = None
    if handoff == "coarse":
        warm_taus = [_DEFAULT_TAUS[0]] * (24 // SU_BLOCK)
        handoff_reason = "early_cap"
    else:
        warm_taus = [tau for tau in _DEFAULT_TAUS for _ in range(16 // SU_BLOCK)]
        handoff_reason = "schedule"

    for tau in warm_taus:
        if tau != last_tau:
            stable = 0
        su.evolve(SU_BLOCK, tau=tau)
        su_sweeps += SU_BLOCK
        energy = measure(su.state, "su", tau)
        stable = stable + 1 if abs(energy - previous) <= SU_TOL else 0
        previous = energy
        last_tau = tau
        if handoff != "legacy" and stable >= PATIENCE:
            handoff_reason = "plateau"
            break

    warm = su.state
    previous = measure(warm, "handoff", last_tau, handoff_reason)
    fu_started = perf_counter()
    fu = _make_full_update(
        warm, ham, bond_dim=bond_dim, environment_bond_dim=16,
        environment_refresh="group", fit_steps=fit_steps,
    )
    blocks = []
    duration = 0.0
    for tau in FU_TAUS:
        stable = 0
        while stable < PATIENCE:
            if perf_counter() - fu_started + duration >= fu_budget:
                break
            block_started = perf_counter()
            fu.evolve(FU_BLOCK, tau=tau)
            blocks.append(tau)
            refinement_sweeps += FU_BLOCK
            energy = measure(fu.state, "fu", tau)
            stable = stable + 1 if abs(energy - previous) <= FU_TOL else 0
            previous = energy
            duration = perf_counter() - block_started
        if stable < PATIENCE:
            break
        measure(fu.state, "fu_stage", tau, "plateau")
    measure(fu.state, "fu_final", blocks[-1] if blocks else None,
            "plateau" if stable >= PATIENCE else "budget")

    fu_started = None
    refinement_sweeps = 0
    control = _make_simple_update(warm, ham, bond_dim=bond_dim)
    for tau in blocks:
        control.evolve(FU_BLOCK, tau=tau)
        refinement_sweeps += FU_BLOCK
        stop = "matched" if refinement_sweeps == FU_BLOCK * len(blocks) else ""
        measure(control.state, "su_control", tau, stop)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=3)
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--bond-dim", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=(0, 1))
    parser.add_argument("--handoffs", nargs="+", choices=("adaptive", "legacy", "coarse"),
                        default=("adaptive", "legacy"))
    parser.add_argument("--fu-seconds", type=float, default=180,
                        help="Approximate FU wall budget per handoff, in seconds.")
    parser.add_argument("--fit-steps", type=int, default=2)
    args = parser.parse_args()
    if min(args.rows, args.cols) < 2 or min(args.fu_seconds, args.fit_steps, args.bond_dim) <= 0:
        parser.error("each side must be at least two, and the FU budget, fit steps and bond dimension must be positive")
    model = Heisenberg2D(args.rows, args.cols, j2=0.5)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()

        def record(row):
            writer.writerow(row)
            stream.flush()
            if row["phase"] in ("handoff", "fu", "fu_stage", "fu_final"):
                print(
                    f"{row['seed']} {row['handoff']} {row['phase']} "
                    f"SU={row['su_sweeps']} refine={row['refinement_sweeps']} tau={row['tau']} "
                    f"E/N={row['energy_per_spin']:.8f} time={row['trial_seconds']:.1f}s {row['stop']}",
                    flush=True,
                )

        for seed in args.seeds:
            for handoff in args.handoffs:
                compare(model, seed, handoff, args.bond_dim, args.fu_seconds, args.fit_steps, record)


if __name__ == "__main__":
    main()
