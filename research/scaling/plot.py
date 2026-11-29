"""Plot runtime and energy for the recorded Heisenberg size sweeps."""

import csv
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, ScalarFormatter


HERE = Path(__file__).resolve().parent
FULL_UPDATE_COLOR = "#9b3770"
COLD_FULL_OPTIONS = {
    "taus": [0.3, 0.1, 0.03, 0.01],
    "full_update_environment_bond_dim": 16,
    "full_update_environment_refresh": "term",
    "full_update_fit_steps": 4,
}
METHODS = {
    "exact": ("Sparse ED", "#343741"),
    "mps": ("Quimb DMRG", "#2563a6"),
    "tenpy": ("TeNPy DMRG", "#539cc3"),
    "peps": ("Quimb Simple Update", "#b85c24"),
    "peps-cuda": ("Simple Update CUDA", "#b85c24"),
    "peps-full": ("Quimb Full Update", FULL_UPDATE_COLOR),
    "peps-full-cuda": ("Full Update CUDA", FULL_UPDATE_COLOR),
    "peps-simple-full": ("Quimb Simple → Full", FULL_UPDATE_COLOR),
    "yastn": ("YASTN NTU", "#20784e"),
    "yastn-cuda": ("YASTN NTU CUDA", "#20784e"),
    "netket-mc": ("NetKet sampled", "#70529b"),
}
PEPS_DEVICE_LABELS = {
    "peps": "Quimb Simple Update (CPU)",
    "peps-cuda": "Quimb Simple Update (GPU)",
    "peps-full": "Quimb Full Update (CPU)",
    "peps-full-cuda": "Quimb Full Update (GPU)",
    "yastn": "YASTN NTU (CPU)",
    "yastn-cuda": "YASTN NTU (GPU)",
}


def read_rows(name, *, optional=False):
    path = HERE / name
    if optional and not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _configuration_key(row, options):
    # The method already identifies the update. The site limit only guards entry to ED.
    solver_options = {key: value for key, value in options.items() if key not in ("update", "max_sites")}
    if solver_options.get("precision") == "float64":
        solver_options.pop("precision")
    if row["method"] in ("peps-full", "peps-full-cuda"):
        solver_options = COLD_FULL_OPTIONS | solver_options
    return (
        int(row["rows"]), int(row["cols"]), float(row["j1"]), float(row["j2"]),
        int(row["seed"]), int(row.get("threads") or 1),
        json.dumps(solver_options, sort_keys=True),
    )


def read_warm_start_size_rows(archived_rows):
    small_cases = [
        {**row, "stage": "size"}
        for row in archived_rows
        if row["method"] == "peps-simple-full" and row["status"] == "ok"
        and json.loads(row["options"])["bond_dim"] == 2
    ]
    checkpoints = [
        row for row in read_rows("peps-warm-scaling.csv", optional=True)
        if row["phase"] == "full" and row["bond_dim"] == "2"
        and row["solver_seconds"] and row["energy_per_site_chi16"]
    ]
    # For each lattice the first row plotted is its last measured FU checkpoint.
    checkpoints.sort(key=lambda row: int(row["sweeps"]), reverse=True)
    return small_cases + [
        {
            **row, "stage": "size", "method": "peps-simple-full",
            "options": json.dumps({
                "bond_dim": int(row["bond_dim"]),
                "boundary_bond_dim": 16,
                "warmup_steps_per_tau": int(row["warmup_steps_per_tau"]),
                "steps_per_tau": 1,
                "taus": json.loads(row["schedule"])[:int(row["sweeps"])],
                "full_update_environment_bond_dim": int(row["environment_bond_dim"]),
                "full_update_environment_refresh": row["environment_refresh"],
                "full_update_fit_steps": int(row["fit_steps"]),
            }),
            "energy_per_site": row["energy_per_site_chi16"],
        }
        for row in checkpoints
    ]


def plot_peps_wall_time(rows):
    runs = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        method = row["method"]
        if method not in PEPS_DEVICE_LABELS or row["status"] != "ok":
            continue
        options = json.loads(row["options"])
        bond_dim = options["bond_dim"]
        if bond_dim not in (2, 4):
            continue
        stage = row.get("stage", "size")
        if stage != "size" and (bond_dim != 4 or stage != "tune"):
            continue
        if (
            options["boundary_bond_dim"], options["steps_per_tau"],
            options.get("precision", "float64"),
        ) != (16, 4, "float64"):
            continue
        if method in ("peps-full", "peps-full-cuda") and any(
            options.get(key, value) != value for key, value in COLD_FULL_OPTIONS.items()
        ):
            continue
        n_sites = int(row["rows"]) * int(row["cols"])
        key = (_configuration_key(row, options), bool(row.get("neel_m2")))
        configuration, samples = runs[bond_dim][method].setdefault(n_sites, (key, []))
        if configuration == key:
            samples.append(float(row["wall_seconds"]))

    timings = {
        bond_dim: {
            method: {size: median(samples) for size, (_, samples) in points.items()}
            for method, points in methods.items()
        }
        for bond_dim, methods in runs.items()
    }
    wall_times = [time for methods in timings.values() for sizes in methods.values() for time in sizes.values()]
    if not wall_times:
        return
    low, high = min(wall_times) / 1.15, max(wall_times) * 1.15
    time_ticks = [time for time in (2, 5, 10, 20, 50, 100, 200, 500) if low <= time <= high]
    for bond_dim, methods in sorted(timings.items()):
        fig, ax = plt.subplots(figsize=(8.8, 5.5))
        for method, label in PEPS_DEVICE_LABELS.items():
            _, color = METHODS[method]
            marker, line = ("s", "--") if method.endswith("-cuda") else ("o", "-")
            completed = sorted(methods.get(method, {}).items())
            if not completed:
                continue
            sizes, times = zip(*completed)
            ax.plot(sizes, times, marker=marker, linestyle=line, color=color, ms=5, lw=1.7, label=label)

        ax.set(xlabel="Number of spins, N", ylabel="Wall time (s)", xscale="log", yscale="log", ylim=(low, high))
        sizes = sorted({size for points in methods.values() for size in points})
        ticks = (4, 6, 12, 18, 24, 36, 48)
        if bond_dim == 2:
            ticks = (4, 6, 9, 12, 16, 20, 24, 36, 64, 100, 256, 576, 1024)
        ax.set_xticks([size for size in ticks if sizes[0] <= size <= sizes[-1]])
        ax.set_yticks(time_ticks)
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(True, which="major", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)

        fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=9, frameon=False)
        fig.suptitle(f"PEPS wall time by lattice size  ·  D = {bond_dim}", y=0.96, fontsize=16, fontweight="bold")
        fig.text(
            0.5, 0.875, "Open Heisenberg model  ·  Float64  ·  Boundary bond cap = 16",
            ha="center", fontsize=10,
        )
        fig.text(
            0.5, 0.116, "16 sweeps per run. Points show the median of matching completed runs.",
            ha="center", fontsize=9,
        )
        fig.subplots_adjust(left=0.11, right=0.97, bottom=0.24, top=0.82)
        fig.savefig(HERE / f"peps-wall-time-d{bond_dim}.png", dpi=180)
        plt.close(fig)


def _cpu_series_label(method, options):
    name, _ = METHODS[method]
    if method == "exact":
        return name
    if method == "mps":
        return f"{name} (M={max(options['bond_dims'])})"
    if method == "tenpy":
        return f"{name} (M={options['bond_dim']})"
    if method == "peps":
        return f"{name} (D={options['bond_dim']}, {4 * options['steps_per_tau']} sweeps)"
    if method == "netket-mc":
        alpha = options["alpha"]
        hidden = "N" if alpha == 1 else f"{alpha}N"
        if options.get("initialization") == "marshall":
            name = "NetKet Marshall"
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
            n_sites = int(row["rows"]) * int(row["cols"])
            options = json.loads(row["options"])
            key = _configuration_key(row, options)
            label = _cpu_series_label(method, options)
            configuration, samples = runs[method].setdefault((n_sites, label), (key, []))
            if configuration == key:
                samples.append((seconds, energy))

    fig, (size_ax, energy_ax) = plt.subplots(1, 2, figsize=(13, 6.5), sharex=True)
    for method, (_, color) in METHODS.items():
        series = defaultdict(list)
        for (n_sites, label), (_, samples) in runs[method].items():
            seconds, energies = zip(*samples)
            series[label].append((n_sites, median(seconds), median(energies)))
        for label, points in series.items():
            marker = "o"
            linestyle = "--" if method == "peps-simple-full" else "-"
            if method == "peps" and label.startswith("Quimb Simple Update (D=4"):
                marker, linestyle = "D", ":"
            sizes, times, energies = zip(*sorted(points))
            size_ax.plot(sizes, times, marker=marker, linestyle=linestyle, ms=4, lw=1.5, label=label, color=color)
            energy_ax.plot(sizes, energies, marker=marker, linestyle=linestyle, ms=4, lw=1.5, label=label, color=color)

    sizes = sorted({n_sites for points in runs.values() for n_sites, _ in points})
    ticks = (4, 6, 9, 12, 24, 36, 64, 100, 256, 576, 1024)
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
    extended_size_rows = read_rows("size-300s.csv", optional=True)
    size_rows = extended_size_rows + peps_rows + cpu_rows
    marshall_rows = read_rows("netket-marshall-scaling.csv", optional=True)
    if any(row["energy_per_site"] for row in marshall_rows):
        size_rows = [row for row in size_rows if row["method"] != "netket-mc"] + marshall_rows
    archived_peps_rows = read_rows("peps-warm-start.csv", optional=True)
    archived_full_rows = [
        {**row, "stage": "size"} for row in archived_peps_rows if row["method"] == "peps-full"
    ]
    d4_wall_rows = read_rows("peps-d4-wall.csv", optional=True)
    trained_d4_rows = read_rows("peps-su-cpu-d4-128-sweeps.csv", optional=True)
    d4_su_rows = trained_d4_rows if any(row["energy_per_site"] for row in trained_d4_rows) else (
        read_rows("peps-su-cpu-d4-sizes.csv", optional=True)
        + [row for row in d4_wall_rows if row["method"] == "peps"]
    )
    warm_size_rows = read_rows("peps-simple-full-cpu-sizes.csv", optional=True)
    plot_size_and_energy(
        size_rows + d4_su_rows + warm_size_rows + read_warm_start_size_rows(archived_peps_rows)
        + [row for row in archived_full_rows if json.loads(row["options"])["bond_dim"] == 2]
    )
    wall_time_rows = [
        row
        for name in (
            "peps-full-cuda-d2.csv", "peps-full-cuda-d4.csv",
            "peps-full-cpu-d2.csv", "peps-full-cpu-d4.csv",
            "peps-full-cuda-d2-repeat.csv", "peps-full-cuda-d2-n20.csv", "peps-full-cuda-d2-n36.csv",
            "peps-full-cuda-d2-small-repeats.csv",
        )
        for row in read_rows(name, optional=True)
    ]
    wall_time_rows += [row for row in extended_size_rows if row["method"] == "peps-full"]
    wall_time_rows += archived_full_rows
    plot_peps_wall_time(d4_wall_rows + wall_time_rows + peps_rows + cuda_rows + cpu_rows)


if __name__ == "__main__":
    main()
