"""Trace an energy-based SU handoff and extended FU on a 6×6 lattice."""

import argparse
import csv
from math import isfinite
from pathlib import Path


HERE = Path(__file__).resolve().parent
BOND_DIM = 2
SEED = 0
BASELINE_DATA = HERE / "data/imaginary-time-6x6.csv"
ADAPTIVE_DATA = HERE / "data/imaginary-time-adaptive-6x6.csv"
TRIAL_DATA = HERE / "data/imaginary-time-schedules-6x6.csv"
SCHEDULES = {
    "SU": ((0.3, 16), (0.1, 16), (0.03, 16), (0.01, 16)),
    "FU": ((0.1, 48), (0.03, 12), (0.01, 12)),
    "NTU": ((0.3, 4), (0.1, 4), (0.03, 4), (0.01, 4)),
}
FU_TRIALS = {
    "constant": ((0.2, 24),),
    "ramp": ((0.3, 10), (0.2, 5), (0.1, 8)),
}
NTU_TRIAL = ((0.15, 8), (0.05, 8))
FIELDS = (
    "method", "step_divisor", "rows", "cols", "bond_dim", "seed",
    "sweeps", "tau", "imaginary_time", "energy_per_spin", "energy_check_chi32", "schedule",
    "rejected_sweep", "rejected_energy_per_spin",
)


def quimb_checkpoints(solver, stages, stride):
    yield 0.0, 0, solver.state
    for tau, count in stages:
        for offset in range(0, count, stride):
            block = min(stride, count - offset)
            previous = solver._n
            solver.evolve(block, tau=tau)
            if solver._n - previous != block:
                raise RuntimeError("Quimb stopped before the next energy checkpoint")
            yield tau, block, solver.state


def ntu_checkpoints(states, stride):
    tau, state = next(states)
    yield tau, 0, state
    for step, (tau, state) in enumerate(states, start=1):
        if step % stride == 0:
            yield tau, stride, state


def write_trace(
    writer, stream, method, checkpoints, measure, *, epsilon=None, patience=2,
    max_energy_increase=None, stages=None, schedule="",
):
    sweeps = stable = 0
    beta = 0.0
    last_row = None
    total_sweeps = sum(count for _, count in (stages if stages is not None else SCHEDULES[method]))
    for tau, count, state in checkpoints:
        sweeps += count
        beta += tau * count
        energy = measure(state, 16)
        previous = last_row["energy_per_spin"] if last_row is not None else None
        if max_energy_increase is not None and previous is not None and (
            not isfinite(energy) or energy - previous > max_energy_increase
        ):
            last_row["rejected_sweep"] = sweeps
            last_row["rejected_energy_per_spin"] = energy
            print(
                f"{method} rejected sweep {sweeps} at E/N={energy:.8f}. "
                f"Retaining sweep {last_row['sweeps']} at E/N={previous:.8f}",
                flush=True,
            )
            break
        if not isfinite(energy):
            raise FloatingPointError(f"{method} returned non-finite energy at sweep {sweeps}")
        if epsilon is not None and previous is not None:
            if tau != last_row["tau"]:
                stable = 0
            stable = stable + 1 if abs(energy - previous) <= epsilon else 0
        if last_row is not None:
            writer.writerow(last_row)
            stream.flush()
        last_row = dict(
            method=method, step_divisor=1, rows=6, cols=6, bond_dim=BOND_DIM, seed=SEED,
            sweeps=sweeps, tau=tau, imaginary_time=round(beta, 12),
            energy_per_spin=energy, energy_check_chi32="", schedule=schedule,
        )
        last_state = state.copy(deep=True) if max_energy_increase is not None else state
        print(f"{method}, sweep {sweeps}, tau {tau:g}, imaginary time {beta:.3f}, E/N={energy:.8f}", flush=True)
        if stable >= patience:
            print(f"{method} cutoff reached with epsilon {epsilon:g}", flush=True)
            break
        if sweeps == total_sweeps:
            break
    else:
        raise RuntimeError(f"Incomplete {method} schedule")

    check = measure(last_state, 32)
    if not isfinite(check):
        raise FloatingPointError(f"{method} returned non-finite energy at boundary cap 32")
    last_row["energy_check_chi32"] = check
    writer.writerow(last_row)
    stream.flush()
    return last_state


def run(output, su_epsilon, compare_schedules=False):
    from quimb.tensor import PEPS
    from peps_handoff import FU_BLOCK, FU_TOL, PATIENCE, SU_BLOCK, SU_TOL
    from tensor_network.models import Heisenberg2D
    from tensor_network.peps import _make_simple_update
    from tensor_network.peps_full import _make_full_update
    from tensor_network.peps_measurement import _boundary_expectation

    model = Heisenberg2D(6, 6, j2=0.5)
    ham = model.peps_hamiltonian()

    def quimb_energy(state, chi):
        return float(_boundary_expectation(state, ham.terms, chi)) / model.n_sites

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        initial = PEPS.rand(6, 6, bond_dim=BOND_DIM, seed=SEED)
        su = _make_simple_update(initial, ham, bond_dim=BOND_DIM)
        warm = write_trace(
            writer, stream, "SU", quimb_checkpoints(su, SCHEDULES["SU"], SU_BLOCK), quimb_energy,
            epsilon=SU_TOL if su_epsilon is None else su_epsilon, patience=PATIENCE,
        )
        trials = FU_TRIALS if compare_schedules else {"": SCHEDULES["FU"]}
        for name, stages in trials.items():
            if name:
                print(f"FU schedule {name}", flush=True)
            fu = _make_full_update(
                warm.copy(deep=True), ham, bond_dim=BOND_DIM,
                environment_bond_dim=16, environment_refresh="group", fit_steps=2,
            )
            write_trace(
                writer, stream, "FU", quimb_checkpoints(fu, stages, FU_BLOCK), quimb_energy,
                max_energy_increase=FU_TOL, stages=stages, schedule=name,
            )

        reference = [
            row for row in read_trace(BASELINE_DATA)
            if row["method"] == "NTU" and row["step_divisor"] == "1"
        ]
        if not compare_schedules and reference and reference[-1]["energy_check_chi32"]:
            writer.writerows(reference)
            return

        from tensor_network.external_tn import _yastn_energy, _yastn_spin_api, _yastn_sweeps

        spin, fpeps = _yastn_spin_api()

        def ntu_energy(state, chi):
            return _yastn_energy(model, state, chi, spin, fpeps) / model.n_sites

        stages = NTU_TRIAL if compare_schedules else SCHEDULES["NTU"]
        states = _yastn_sweeps(model, stages, spin, fpeps, bond_dim=BOND_DIM, seed=SEED)
        write_trace(
            writer, stream, "NTU", ntu_checkpoints(states, 2), ntu_energy,
            stages=stages, schedule="half" if compare_schedules else "",
        )


def read_trace(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def comparison_traces(rows, method):
    if method == "FU":
        return (
            (
                [r for r in read_trace(ADAPTIVE_DATA) if r["method"] == "FU"],
                "48 × 0.1, 10 × 0.03", "0.55", "--", "o",
            ),
            (
                [r for r in rows if r["method"] == "FU" and r["schedule"] == "constant"],
                "24 × 0.2", "#31679b", "-", "o",
            ),
            (
                [r for r in rows if r["method"] == "FU" and r["schedule"] == "ramp"],
                "10 × 0.3, 5 × 0.2, 8 × 0.1", "#bb5d28", "-", "s",
            ),
        )
    return (
        (
            [r for r in read_trace(BASELINE_DATA) if r["method"] == "NTU" and r["step_divisor"] == "1"
             and float(r["imaginary_time"]) <= 1.6],
            "4 × 0.3, 4 × 0.1", "0.55", "--", "o",
        ),
        (
            [r for r in rows if r["method"] == "NTU" and r["schedule"] == "half"],
            "8 × 0.15, 8 × 0.05", "#31679b", "-", "s",
        ),
    )


def plot(data, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    rows = read_trace(data)
    if not rows:
        raise ValueError(f"No checkpoint data in {data}")
    half_step_study = any(row["step_divisor"] == "2" for row in rows)
    schedule_study = any(row.get("schedule") for row in rows)
    reference = [] if half_step_study or schedule_study else read_trace(BASELINE_DATA)
    methods = ("FU", "NTU") if schedule_study else tuple(SCHEDULES)
    fig, axes = plt.subplots(len(methods), 2, figsize=(10.4, 6.7 if schedule_study else 8.6), sharey="row")
    for row_index, method in enumerate(methods):
        primary = [r for r in rows if r["method"] == method and r["step_divisor"] == "1"]
        if schedule_study:
            traces = comparison_traces(rows, method)
        elif half_step_study:
            alternate = [r for r in rows if r["method"] == method and r["step_divisor"] == "2"]
            traces = (
                (primary, "Original time steps", "#31679b", "-", "o"),
                (alternate, "Half time steps", "#bb5d28", "-", "s"),
            )
        else:
            earlier = [
                r for r in reference
                if r["method"] == method and method != "NTU" and r["step_divisor"] == "1"
            ]
            traces = (
                (earlier, "Earlier fixed schedule", "0.55", "--", "o"),
                (
                    primary, "NTU reference" if method == "NTU" else "Adaptive SU and extended FU",
                    "#31679b", "-", "o",
                ),
            )
        for col_index, x_column in enumerate(("sweeps", "imaginary_time")):
            axis = axes[row_index, col_index]
            for trace, label, color, line_style, marker in traces:
                if trace:
                    axis.plot(
                        [float(r[x_column]) for r in trace], [float(r["energy_per_spin"]) for r in trace],
                        label=label, color=color, linestyle=line_style, marker=marker, lw=1.6, ms=3.8,
                    )
            axis.grid(alpha=0.22)
            axis.spines[["top", "right"]].set_visible(False)
            axis.ticklabel_format(axis="y", style="plain", useOffset=False)
            axis.yaxis.set_major_locator(MaxNLocator(5))
            if col_index == 0:
                axis.set_ylabel(f"{method}\nEnergy per spin")
                axis.xaxis.set_major_locator(MaxNLocator(6, integer=True))
            else:
                if schedule_study:
                    if method == "FU":
                        axis.axvline(4.8, color="0.70", linestyle=":", lw=0.9, zorder=0)
                    axis.legend(loc="upper right", frameon=False, fontsize=8.5)
                else:
                    for left, right in zip(primary[1:], primary[2:]):
                        if left["tau"] != right["tau"]:
                            axis.axvline(float(left[x_column]), color="0.65", linestyle=":", lw=0.9, zorder=0)
                axis.xaxis.set_major_locator(MaxNLocator(6))
    axes[0, 0].set_title("Energy vs sweeps")
    axes[0, 1].set_title("Energy vs imaginary time")
    axes[-1, 0].set_xlabel("Completed sweeps")
    axes[-1, 1].set_xlabel("Accumulated imaginary time")
    if schedule_study:
        title = "Full Update and NTU schedules on 6×6"
    else:
        title = "Imaginary-time evolution on 6×6" if half_step_study else "SU handoff and longer FU on 6×6"
    fig.suptitle(title, y=0.975, fontsize=16, fontweight="bold")
    fig.text(
        0.5, 0.918 if schedule_study else 0.936,
        "Open Heisenberg model  ·  J₁ = 1, J₂ = 0.5  ·  D = 2  ·  FU time starts at the SU handoff",
        ha="center", fontsize=9.5,
    )
    if not schedule_study:
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.subplots_adjust(left=0.115, right=0.97, top=0.86 if schedule_study else 0.88,
                        bottom=0.10 if schedule_study else 0.11, hspace=0.31, wspace=0.12)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--compare-schedules", action="store_true", help="run the coarse FU and half-step NTU study")
    parser.add_argument("--su-epsilon", type=float, help="SU energy-per-spin tolerance per four sweeps")
    parser.add_argument("--plot", type=Path, help="render an existing trace to this image path")
    args = parser.parse_args()
    if args.su_epsilon is not None and (not isfinite(args.su_epsilon) or args.su_epsilon < 0):
        parser.error("--su-epsilon must be finite and nonnegative")
    data = args.data if args.data is not None else (TRIAL_DATA if args.compare_schedules else ADAPTIVE_DATA)
    if args.plot:
        plot(data, args.plot)
    else:
        run(data, args.su_epsilon, args.compare_schedules)


if __name__ == "__main__":
    main()
