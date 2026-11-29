"""Plot runtime and energy for the recorded Heisenberg size sweeps."""

import csv
import json
from collections import defaultdict
from math import isfinite, prod
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, ScalarFormatter


HERE = Path(__file__).resolve().parent
METHODS = {
    "exact": ("Sparse ED", "#343741"),
    "mps": ("Quimb DMRG", "#2563a6"),
    "tenpy": ("TeNPy DMRG", "#539cc3"),
    "peps": ("Quimb Simple Update", "#b85c24"),
    "peps-cuda": ("Simple Update CUDA", "#b85c24"),
    "peps-full": ("Quimb Full Update", "#9b3770"),
    "peps-simple-full": ("Quimb Simple → Full", "#705b20"),
    "yastn": ("YASTN NTU", "#20784e"),
    "yastn-cuda": ("YASTN NTU CUDA", "#20784e"),
    "netket-mc": ("NetKet sampled", "#70529b"),
}
PEPS_DEVICE_LABELS = {
    "peps": "Quimb Simple Update (CPU, D=2)",
    "peps-cuda": "Quimb Simple Update (GPU, D=2)",
    "yastn": "YASTN NTU (CPU, D=2)",
    "yastn-cuda": "YASTN NTU (GPU, D=2)",
}


def read_rows(name, *, optional=False):
    path = HERE / name
    if optional and not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def plot_peps_wall_time(rows):
    timings = defaultdict(dict)
    for row in rows:
        method = row["method"]
        if row["stage"] != "size" or method not in PEPS_DEVICE_LABELS or row["status"] != "ok":
            continue
        options = json.loads(row["options"])
        if (
            options["bond_dim"], options["boundary_bond_dim"], options["steps_per_tau"],
            options.get("precision", "float64"),
        ) != (2, 16, 4, "float64"):
            continue
        timings[method].setdefault(int(row["n_sites"]), float(row["wall_seconds"]))

    fig, ax = plt.subplots(figsize=(9.4, 5.7))
    for method, label in PEPS_DEVICE_LABELS.items():
        _, color = METHODS[method]
        marker, line = ("s", "--") if method.endswith("-cuda") else ("o", "-")
        completed = sorted(timings[method].items())
        if not completed:
            continue
        ax.plot(
            [size for size, _ in completed], [time for _, time in completed],
            marker=marker, linestyle=line, color=color, ms=5, lw=1.7, label=label,
        )

    ax.set(xlabel="Number of spins, N", ylabel="Wall time (s)", xscale="log", yscale="log")
    sizes = sorted({size for points in timings.values() for size in points})
    ticks = (4, 6, 9, 12, 24, 64, 100, 256, 576, 1024)
    ax.set_xticks([size for size in ticks if sizes[0] <= size <= sizes[-1]])
    ax.xaxis.set_major_formatter(ScalarFormatter())
    low, high = ax.get_ylim()
    ax.set_yticks([time for time in (2, 5, 10, 20, 50, 100, 200, 500) if low <= time <= high])
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="major", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", ncol=2, fontsize=9, framealpha=0.95)
    fig.suptitle("PEPS wall time by lattice size", y=0.96, fontsize=16, fontweight="bold")
    fig.text(
        0.5, 0.87, "Open Heisenberg model  ·  Float64  ·  Boundary bond cap = 16",
        ha="center", fontsize=10,
    )
    fig.text(
        0.10, 0.035, "Four sweeps per time step. Wall time includes startup and scheduled measurements.",
        fontsize=9,
    )
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.16, top=0.83)
    fig.savefig(HERE / "peps-wall-time.png", dpi=180)
    plt.close(fig)


def _cpu_series_label(method, options):
    name, _ = METHODS[method]
    if method == "exact":
        return name
    if method == "mps":
        return f"{name} (M={max(options['bond_dims'])})"
    if method == "tenpy":
        return f"{name} (M={options['bond_dim']})"
    if method == "netket-mc":
        alpha = options["alpha"]
        hidden = "N" if alpha == 1 else f"{alpha}N"
        return f"{name} ({hidden} hidden, {options['n_samples']} samples)"
    return f"{name} (D={options['bond_dim']})"


def plot_size_and_energy(rows):
    runs = defaultdict(dict)
    for row in rows:
        method = row["method"]
        if row["stage"] != "size" or method not in METHODS or method.endswith("-cuda"):
            continue
        if not row["solver_seconds"] or not row["energy_per_site"]:
            continue
        if (float(row["j1"]), float(row["j2"])) != (1.0, 0.5):
            continue
        seconds = float(row["solver_seconds"])
        energy = float(row["energy_per_site"])
        if seconds > 0 and isfinite(seconds) and isfinite(energy):
            shape = int(row["rows"]), int(row["cols"])
            label = _cpu_series_label(method, json.loads(row["options"]))
            runs[method].setdefault(shape, (seconds, energy, label))

    fig, (size_ax, energy_ax) = plt.subplots(1, 2, figsize=(13, 6.5), sharex=True)
    for method, (_, color) in METHODS.items():
        series = defaultdict(list)
        for shape, (seconds, energy, label) in runs[method].items():
            series[label].append((prod(shape), seconds, energy))
        for label, points in series.items():
            sizes, times, energies = zip(*sorted(points))
            size_ax.plot(sizes, times, "o-", ms=4, lw=1.5, label=label, color=color)
            energy_ax.plot(sizes, energies, "o-", ms=4, lw=1.5, label=label, color=color)

    sizes = sorted({prod(shape) for points in runs.values() for shape in points})
    ticks = (4, 6, 9, 12, 24, 64, 100, 256, 576, 1024)
    size_ax.set(title="Runtime", ylabel="Solver time (s)", yscale="log", xscale="log")
    energy_ax.set(title="Energy", ylabel="Energy per spin, E/N")
    size_ax.set_xticks([n for n in ticks if sizes[0] <= n <= sizes[-1]])
    size_ax.xaxis.set_major_formatter(ScalarFormatter())
    for axes in (size_ax, energy_ax):
        axes.set_xlabel("Number of spins, N")
        axes.grid(True, which="major", alpha=0.2)
        axes.spines[["top", "right"]].set_visible(False)

    fig.suptitle("CPU scaling on open Heisenberg lattices  ·  J₁ = 1, J₂ = 0.5", y=0.95, fontsize=16, fontweight="bold")
    fig.legend(*energy_ax.get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.24, top=0.85, wspace=0.23)
    fig.savefig(HERE / "scaling.png", dpi=150)
    plt.close(fig)


def main():
    cpu_rows = read_rows("cpu.csv") + read_rows("large.csv")
    peps_rows = read_rows("peps-300s.csv", optional=True)
    cuda_rows = read_rows("cuda-extended.csv", optional=True) + read_rows("cuda.csv")
    plot_size_and_energy(read_rows("size-300s.csv", optional=True) + peps_rows + cpu_rows)
    plot_peps_wall_time(peps_rows + cuda_rows + cpu_rows)


if __name__ == "__main__":
    main()
