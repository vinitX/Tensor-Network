"""Plot the recorded Heisenberg size and accuracy sweeps with Matplotlib."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter


HERE = Path(__file__).resolve().parent
METHODS = {
    "exact": ("Sparse ED", "#343741"),
    "mps": ("Quimb DMRG", "#2563a6"),
    "tenpy": ("TeNPy DMRG", "#539cc3"),
    "peps": ("Quimb Simple Update", "#b85c24"),
    "peps-cuda": ("Simple Update CUDA", "#b85c24"),
    "peps-full": ("Quimb Full Update", "#9b3770"),
    "yastn": ("YASTN NTU", "#20784e"),
    "yastn-cuda": ("YASTN NTU CUDA", "#20784e"),
    "netket": ("NetKet full sum", "#7a57a0"),
    "netket-mc": ("NetKet sampled", "#378277"),
    "qiskit": ("Qiskit VQE", "#947522"),
}


def read_rows(name):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    cpu = read_rows("cpu.csv")
    size_rows = cpu + read_rows("large.csv") + read_rows("cuda.csv")
    series = defaultdict(dict)
    for row in size_rows:
        if row["stage"] == "size" and row["solver_seconds"]:
            series[row["method"]].setdefault(int(row["n_sites"]), float(row["solver_seconds"]))

    fig, (size_ax, accuracy_ax) = plt.subplots(1, 2, figsize=(12, 6))
    for method, (label, color) in METHODS.items():
        points = sorted(series[method].items())
        if points:
            sizes, times = zip(*points)
            size_ax.plot(
                sizes, times, "s--" if method.endswith("-cuda") else "o-",
                ms=4, lw=1.6, label=label, color=color,
            )
    size_ax.set(title="Size sweep", xlabel="Spins, N", ylabel="Solver time (s)", xscale="log", yscale="log")
    ticks = [n for n in (6, 12, 24, 48, 100, 256, 576) if any(max(s, default=0) >= n for s in series.values())]
    size_ax.set_xticks(ticks)
    size_ax.xaxis.set_major_formatter(ScalarFormatter())
    size_ax.legend(fontsize=8, ncol=2, loc="lower right")

    for method in ("mps", "tenpy"):
        points = []
        for row in cpu:
            if row["stage"] == "tune" and row["method"] == method and row["energy_error_per_site"]:
                options = json.loads(row["options"])
                bond_dim = options["bond_dims"][0] if method == "mps" else options["bond_dim"]
                points.append((bond_dim, float(row["solver_seconds"]), abs(float(row["energy_error_per_site"]))))
        points.sort()
        label, color = METHODS[method]
        accuracy_ax.plot([x for _, x, _ in points], [y for _, _, y in points], "o-", ms=5, label=label, color=color)
        for bond_dim, x, y in points:
            accuracy_ax.annotate(str(bond_dim), (x, y), xytext=(4, 3), textcoords="offset points", fontsize=8)
    accuracy_ax.set(
        title="4×4 MPS accuracy by bond cap", xlabel="Solver time (s)",
        ylabel="Absolute energy error per site vs ED", yscale="log",
    )
    accuracy_ax.legend(loc="upper right", fontsize=9)
    for axes in (size_ax, accuracy_ax):
        axes.grid(True, which="major", alpha=0.2)
        axes.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Open Heisenberg lattices at J₁ = 1, J₂ = 0.5", fontsize=14, fontweight="bold")
    fig.tight_layout(pad=2)
    fig.savefig(HERE / "scaling.png", dpi=150)


if __name__ == "__main__":
    main()
