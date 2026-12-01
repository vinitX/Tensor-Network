"""Trace the D=2 size sweep by update phase and plot its convergence."""

import argparse
import csv
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path

from imaginary_time import (
    ADAPTIVE_DATA, FIELDS, HERE, TRIAL_DATA, ntu_checkpoints, read_trace, write_trace,
)


DATA = HERE / "data"
SIZES = ((2, 2), (3, 2), (3, 3), (3, 4), (4, 4), (4, 5), (4, 6), (5, 6),
         (6, 6), (6, 8), (8, 8), (8, 10), (10, 10))
PHASES = ("SU", "FU", "NTU")


def trace(shape, method, *, steps=None):
    from tensor_network.models import Heisenberg2D
    from tensor_network.scaling import SOLVER_OPTIONS, TUNED_PEPS_OPTIONS, _tuned_peps_sweeps

    rows, cols = shape
    model = Heisenberg2D(rows, cols, j2=0.5)
    seed = 4 if method == "quimb" and shape == (4, 6) else 0
    path = DATA / f"convergence-d2-{rows}x{cols}-{method}.csv"
    base_method = "peps-simple-full" if method == "quimb" else "yastn"
    sweep_limit = steps or _tuned_peps_sweeps(base_method, model.n_sites)
    if path.is_file() and steps is None:
        previous = read_trace(path)
        final = previous[-1] if previous else {}
        if final.get("method") == ("FU" if method == "quimb" else "NTU") and (
            int(final["sweeps"]) == sweep_limit or final["rejected_sweep"]
        ):
            return
    DATA.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        common = dict(shape=shape, seed=seed, check_bond_dim=None, verbose=False)
        if method == "quimb":
            from quimb.tensor import PEPS

            from tensor_network.peps import _DEFAULT_TAUS, _make_simple_update, _quimb_checkpoints
            from tensor_network.peps_full import _make_full_update
            from tensor_network.peps_measurement import _boundary_expectation

            settings = TUNED_PEPS_OPTIONS["peps-simple-full"]
            ham = model.peps_hamiltonian()
            warmup_sweeps = SOLVER_OPTIONS["peps-simple-full"]["warmup_steps_per_tau"]
            warmup = tuple((tau, warmup_sweeps) for tau in _DEFAULT_TAUS)

            def energy(state, chi):
                return float(_boundary_expectation(state, ham.terms, chi)) / model.n_sites

            su = _make_simple_update(PEPS.rand(rows, cols, bond_dim=2, seed=seed), ham, bond_dim=2)
            warm = write_trace(
                writer, stream, "SU", _quimb_checkpoints(su, warmup, 4), energy,
                stages=warmup, epsilon=settings["warmup_energy_tolerance"], **common,
            )
            fu = _make_full_update(
                warm, ham, bond_dim=2, environment_bond_dim=16,
                environment_refresh=settings["full_update_environment_refresh"],
                fit_steps=settings["full_update_fit_steps"],
            )
            stages = tuple((tau, sweep_limit) for tau in settings["taus"])
            write_trace(
                writer, stream, "FU", _quimb_checkpoints(fu, stages, 2), energy, stages=stages,
                max_energy_increase=settings["full_update_max_energy_increase"], **common,
            )
        else:
            from tensor_network.external_tn import _yastn_energy, _yastn_spin_api, _yastn_sweeps

            settings = TUNED_PEPS_OPTIONS["yastn"]
            spin, fpeps = _yastn_spin_api()

            def energy(state, chi):
                return _yastn_energy(model, state, chi, spin, fpeps) / model.n_sites

            stages = tuple((tau, sweep_limit) for tau in settings["taus"])
            states = _yastn_sweeps(model, stages, spin, fpeps, bond_dim=2, seed=seed)
            write_trace(
                writer, stream, "NTU", ntu_checkpoints(states, 2), energy, stages=stages, **common,
            )
    print(f"Completed {rows}x{cols} {method} trace in {path.name}", flush=True)


def traces(shape):
    rows, cols = shape
    cases = [
        row for method in ("quimb", "ntu")
        for row in read_trace(DATA / f"convergence-d2-{rows}x{cols}-{method}.csv")
    ]
    if shape == (6, 6):
        # Reuse matching checkpoints from the original 6x6 study when available.
        measured = {row["method"] for row in cases}
        cases += [row for row in read_trace(ADAPTIVE_DATA)
                  if row["method"] not in measured and
                  (row["method"] == "SU" or (row["method"] == "FU" and int(row["sweeps"]) <= 48))]
        if "NTU" not in measured:
            cases += [row for row in read_trace(TRIAL_DATA)
                      if row["method"] == "NTU" and row["schedule"] == "half" and int(row["sweeps"]) <= 8]
    return cases


def exact_references():
    return {
        (int(row["rows"]), int(row["cols"])): float(row["energy_per_site"])
        for name in ("cpu.csv", "size-300s.csv") for row in read_trace(DATA / name)
        if row["method"] == "exact" and row["status"] == "ok"
        and (float(row["j1"]), float(row["j2"])) == (1.0, 0.5)
    }


def read_adaptive_runs(paths):
    runs = defaultdict(dict)
    for path in paths:
        for row in read_trace(path):
            if row["status"] != "ok" or not row["energy_checkpoints"]:
                continue
            shape = int(row["rows"]), int(row["cols"])
            checkpoints = json.loads(row["energy_checkpoints"])
            for phase in PHASES:
                points = [point for point in checkpoints if point["phase"] == phase]
                if points:
                    runs[shape].setdefault(phase, points)
    return runs


def plot_adaptive_phase(ax, points, phase, axis, color, offset):
    attempts = defaultdict(list)
    for point in points:
        attempt = point["attempt"] if phase == "SU" else 1
        if point["decision"] != "rejected":
            attempts[attempt].append(point)
    for attempt, trace in attempts.items():
        ax.plot(
            [point[axis] + offset for point in trace], [point["energy_per_site"] for point in trace],
            color=color, marker="o", ms=2.5, lw=1.4,
            linestyle="-" if attempt == max(attempts) else "--",
        )
    for point in points:
        mark = {"retry": "D", "reduce_tau": "D", "rejected": "x"}.get(point["decision"])
        if mark and point["energy_per_site"] is not None:
            ax.plot(point[axis] + offset, point["energy_per_site"], marker=mark, color=color,
                    markerfacecolor="white", ms=5)


def plot(output, *, axis="imaginary_time", adaptive_paths=()):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    adaptive = read_adaptive_runs(adaptive_paths)
    sizes = tuple(shape for shape in SIZES if shape in adaptive) if adaptive_paths else SIZES
    if not sizes:
        raise ValueError("No completed adaptive runs to plot")
    fig, axes = plt.subplots(len(sizes), len(PHASES), figsize=(11, 1.72 * len(sizes) + 0.65),
                             layout="constrained", squeeze=False)
    fig.suptitle("D = 2 PEPS convergence · Open J₁ = 1, J₂ = 0.5 Heisenberg model", fontsize=15)
    colors = ("#b85c24", "#9b3770", "#20784e")
    references = exact_references()
    for row_axes, shape in zip(axes, sizes):
        records = traces(shape)
        adaptive_phases = adaptive.get(shape, {})
        baseline_warmup = [float(p["imaginary_time"]) for p in records if p["method"] == "SU"]
        adaptive_warmup = [p["imaginary_time"] for p in adaptive_phases.get("SU", []) if p["decision"] == "handoff"]
        for ax, phase, color in zip(row_axes, PHASES, colors):
            points = [row for row in records if row["method"] == phase]
            comparison = adaptive_phases.get(phase, [])
            fu_time = axis == "imaginary_time" and phase == "FU"
            offset = baseline_warmup[-1] if fu_time and baseline_warmup else 0
            comparison_offset = adaptive_warmup[-1] if fu_time and adaptive_warmup else 0
            ax.yaxis.set_major_locator(MaxNLocator(3))
            ax.xaxis.set_major_locator(MaxNLocator(6, integer=axis == "sweeps"))
            ax.grid(alpha=0.18)
            ax.spines[["top", "right"]].set_visible(False)
            if ax is row_axes[0]:
                ax.set_ylabel(f"{shape[0]}×{shape[1]}\nE/N")
            if not points and not comparison:
                ax.text(0.5, 0.5, "Awaiting data", ha="center", va="center", transform=ax.transAxes)
                continue
            baseline_color = "0.55" if adaptive_paths else color
            if points:
                ax.plot([float(row[axis]) + offset for row in points], [float(row["energy_per_spin"]) for row in points],
                        color=baseline_color, marker="o", ms=2.5, lw=1.3)
            if comparison:
                plot_adaptive_phase(ax, comparison, phase, axis, color, comparison_offset)
            if shape in references:
                ax.axhline(references[shape], color="0.38", lw=0.8, ls=":")
            last = points[-1] if points else {}
            if last.get("rejected_sweep") and isfinite(float(last["rejected_energy_per_spin"])):
                rejected = float(last["rejected_sweep"])
                if axis != "sweeps":
                    rejected = float(last[axis]) + (rejected - float(last["sweeps"])) * float(last["tau"])
                ax.plot(rejected + offset, float(last["rejected_energy_per_spin"]),
                        marker="x", color=baseline_color, ms=5)
    for ax, phase in zip(axes[0], ("Simple Update warm-up", "Full Update refinement", "YASTN Neighborhood Update")):
        ax.set_title(phase)
    x_label = "Sweeps in this phase" if axis == "sweeps" else "Accumulated imaginary time, β = Στ"
    notes = f"{x_label}  ·  Dotted lines show exact energies  ·  × marks a rejected checkpoint"
    if adaptive_paths:
        height = fig.get_figheight()
        footer = 0.68 / height
        fig.get_layout_engine().set(rect=(0, footer, 1, 1 - footer))
        fig.legend(handles=[
            Line2D([], [], color="0.55", label="Tuned baseline"),
            Line2D([], [], color="#9b3770", label="Adaptive schedule"),
            Line2D([], [], color="0.28", marker="D", markerfacecolor="white", linestyle="none", label="Reduce τ"),
        ], loc="lower center", bbox_to_anchor=(0.5, 0.24 / height), ncols=3, frameon=False)
        fig.supxlabel(notes, y=0.035 / height)
    else:
        fig.supxlabel(notes)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=[f"{rows}x{cols}" for rows, cols in SIZES])
    parser.add_argument("--method", choices=("quimb", "ntu"))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--compare-adaptive", type=Path, nargs="+", metavar="CSV")
    parser.add_argument("--axis", choices=("sweeps", "imaginary_time"), default="imaginary_time")
    args = parser.parse_args()
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if args.plot:
        plot(args.plot, axis=args.axis, adaptive_paths=args.compare_adaptive or ())
    elif args.size and args.method:
        trace(tuple(map(int, args.size.split("x"))), args.method, steps=args.steps)
    else:
        parser.error("use --plot or supply --size and --method")


if __name__ == "__main__":
    main()
