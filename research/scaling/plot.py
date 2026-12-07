"""Plot runtime and energy for the recorded Heisenberg size sweeps."""

import argparse
import csv
import json
from ast import literal_eval
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, ScalarFormatter, StrMethodFormatter


HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
FULL_UPDATE_COLOR = "#9b3770"
COLD_FULL_METHODS = ("peps-full", "peps-full-cuda")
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
    path = DATA_DIR / name
    if optional and not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _configuration_key(row, options):
    # The method already identifies the update. The site limit only guards entry to ED.
    solver_options = {key: value for key, value in options.items() if key not in ("update", "max_sites")}
    if solver_options.get("precision") == "float64":
        solver_options.pop("precision")
    if row["method"] in COLD_FULL_METHODS:
        solver_options = COLD_FULL_OPTIONS | solver_options
    return (
        int(row["rows"]), int(row["cols"]), float(row["j1"]), float(row["j2"]),
        int(row["seed"]), int(row.get("threads") or 1),
        json.dumps(solver_options, sort_keys=True),
    )


def read_tuned_size_rows(pattern="tuned-*.csv", *, bond_dim=2):
    cases = defaultdict(lambda: defaultdict(list))
    for path in sorted(DATA_DIR.glob(pattern)):
        for row in read_rows(path.name):
            if row["stage"] != "size" or row["status"] != "ok" or not row.get("energy_per_site"):
                continue
            if row["method"] not in ("peps-simple-full", "yastn"):
                continue
            if (float(row["j1"]), float(row["j2"])) != (1.0, 0.5):
                continue
            options = json.loads(row["options"])
            if options["bond_dim"] != bond_dim or not isfinite(float(row["energy_per_site"])):
                continue
            key = _configuration_key(row, options)
            cases[row["method"], key[:2]][key].append(row)

    # Use the same configuration for energy and runtime. Matching repeats give medians.
    return [
        row for configs in cases.values()
        for row in min(
            configs.values(), key=lambda runs: median(float(run["energy_per_site"]) for run in runs)
        )
    ]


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


def read_screened_handoff_rows(baseline_rows):
    checkpoints = [
        row for row in read_rows("peps-4x6-d2-handoff.csv", optional=True)
        if row["phase"] == "fu_final" and row["energy_check_chi32"]
        and isfinite(float(row["energy_check_chi32"]))
    ]
    if not checkpoints:
        return []
    best = min(checkpoints, key=lambda row: float(row["energy_check_chi32"]))
    baseline = min(
        (float(row["energy_per_site"]) for row in baseline_rows
         if (row["rows"], row["cols"]) == ("4", "6") and row["energy_per_site"]),
        default=float("inf"),
    )
    energy = float(best["energy_per_spin"])
    if not isfinite(energy) or energy >= baseline:
        return []
    return [{
        **best, "stage": "size", "method": "peps-simple-full", "j1": 1, "j2": 0.5,
        "energy_per_site": energy,
        "options": json.dumps({
            "bond_dim": int(best["bond_dim"]),
            "handoff": best["handoff"],
            "warmup_sweeps": int(best["su_sweeps"]),
            "refinement_sweeps": int(best["refinement_sweeps"]),
            "full_update_fit_steps": int(best["fit_steps"]),
        }),
    }]


def read_netket_refinements():
    energies = {}
    for run in ("continuation", "resumed"):
        for path in sorted(DATA_DIR.glob(f"netket-*x*-{run}.csv")):
            for row in read_rows(path.name):
                if row["phase"] == "frozen" and row["iterations"] == "200":
                    # The original 10x10 files predate the lattice columns.
                    n_rows, n_cols = int(row.get("rows", 10)), int(row.get("cols", 10))
                    if (n_rows, n_cols) != (3, 3):
                        energies[n_rows * n_cols] = float(row["energy_per_spin"])
    return energies


def _read_d4_sweep_profiles(pattern, phase, expected):
    expected = {"bond_dim": 4, "tau": 0.1, "sweeps": 4, "seed": 0} | expected
    for path in sorted(DATA_DIR.glob(pattern)):
        trace = read_rows(path.name)
        if not trace or trace[-1]["phase"] not in ("result", "worker") or trace[-1]["status"] != "ok":
            continue
        detail = trace[0]["detail"]
        settings = literal_eval(detail[detail.index("{"):])
        if any(settings.get(key) != value for key, value in expected.items()):
            continue
        shape = (settings["rows"], settings["cols"])
        if shape == (2, 2):
            continue
        sweeps = [row for row in trace if row["phase"] == phase and row["status"] == "ok"]
        if [int(row["sweep"]) for row in sweeps] != [1, 2, 3, 4]:
            continue
        yield shape, settings["device"], median(float(row["seconds"]) for row in sweeps), trace


def read_d4_simple_sweep_times():
    expected = {"simple_update": True, "dtype": "float64"}
    samples = defaultdict(lambda: defaultdict(list))
    for (rows, cols), device, seconds, _ in _read_d4_sweep_profiles(
        "d4-su-sweeps-*.csv", "su_sweep", expected,
    ):
        method = "peps-cuda" if device == "cuda" else "peps"
        samples[method][rows * cols].append(seconds)
    return {method: {size: median(times) for size, times in points.items()}
            for method, points in samples.items()}


def read_d4_full_sweep_times():
    expected = {
        "chi": 16,
        "energy_chi": 16,
        "dtype": "float32",
        "energy_dtype": "float64",
        "optimizer": "auto",
        "energy_optimizer": "auto",
        "serial_path_search": True,
        "refresh": "group",
        "fit_steps": 2,
        "fit_rcond": 1e-5,
        "warmup_sweeps_per_tau": 4,
        "wall_only": True,
    }
    samples = defaultdict(list)
    for shape, device, seconds, trace in _read_d4_sweep_profiles(
        "d4-fu-rank-aware-*.csv", "fu_sweep", expected,
    ):
        energy = float(next((row["energy_per_spin"] for row in trace if row["phase"] == "result"), "nan"))
        if isfinite(energy):
            samples[shape, device].append((seconds, energy))

    timings = {method: {} for method in COLD_FULL_METHODS}
    discrepant = set()
    for shape in sorted({key[0] for key in samples}):
        cpu = samples.get((shape, "cpu"))
        gpu = samples.get((shape, "cuda"))
        n_sites = shape[0] * shape[1]
        for method, measurements in zip(COLD_FULL_METHODS, (cpu, gpu)):
            if measurements:
                timings[method][n_sites] = median(time for time, _ in measurements)
        if cpu and gpu:
            cpu_energy = median(energy for _, energy in cpu)
            gpu_energy = median(energy for _, energy in gpu)
            if abs(cpu_energy - gpu_energy) > 0.001:
                discrepant.add(n_sites)
    return timings, discrepant


def plot_peps_wall_time(rows, *, bond_dims=(2, 4)):
    runs = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        method = row["method"]
        if method not in PEPS_DEVICE_LABELS or row["status"] != "ok":
            continue
        options = json.loads(row["options"])
        bond_dim = options["bond_dim"]
        if bond_dim not in bond_dims or (bond_dim == 4 and method.startswith("yastn")):
            continue
        stage = row.get("stage", "size")
        if stage != "size" and (bond_dim != 4 or stage != "tune"):
            continue
        if (options["boundary_bond_dim"], options.get("precision", "float64")) != (16, "float64"):
            continue
        n_sites = int(row["rows"]) * int(row["cols"])
        per_sweep = bond_dim == 4
        if per_sweep and n_sites == 4:
            continue
        full_update = method in COLD_FULL_METHODS
        one_sweep = per_sweep and full_update and n_sites >= 18
        steps_per_tau = 1 if per_sweep and full_update else 4
        if options["steps_per_tau"] != steps_per_tau:
            continue
        if one_sweep and options.get("taus") != [0.3]:
            continue
        full_options = COLD_FULL_OPTIONS | {"taus": [0.3]} if one_sweep else COLD_FULL_OPTIONS
        if full_update and any(
            options.get(key, value) != value for key, value in full_options.items()
        ):
            continue
        sweeps = 1 if one_sweep else 4 * steps_per_tau
        key = (_configuration_key(row, options), bool(row.get("neel_m2")))
        configuration, samples = runs[bond_dim][method].setdefault(n_sites, (key, []))
        if configuration == key:
            seconds = float(row["wall_seconds"])
            samples.append(seconds / sweeps if per_sweep else seconds)

    d4_timings, d4_discrepant = read_d4_full_sweep_times() if 4 in bond_dims else ({}, set())
    d4_simple_timings = read_d4_simple_sweep_times() if 4 in bond_dims else {}
    if any(d4_timings.values()) or d4_simple_timings:
        runs.setdefault(4, {})
    for bond_dim, methods in sorted(runs.items()):
        per_sweep = bond_dim == 4
        timings = {
            method: {size: median(samples) for size, (_, samples) in points.items()}
            for method, points in methods.items()
        }
        optimized = per_sweep and any(d4_timings.values())
        discrepant = d4_discrepant if optimized else set()
        if optimized:
            timings.update(d4_timings)
        if per_sweep:
            timings.update(d4_simple_timings)

        wall_times = [seconds for points in timings.values() for seconds in points.values()]
        low, high = min(wall_times) / 1.15, max(wall_times) * 1.15
        time_ticks = [
            seconds for seconds in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500)
            if low <= seconds <= high
        ]
        fig, ax = plt.subplots(figsize=(8.8, 5.5))
        for method, label in PEPS_DEVICE_LABELS.items():
            _, color = METHODS[method]
            marker, line = ("s", "--") if method.endswith("-cuda") else ("o", "-")
            completed = sorted(timings.get(method, {}).items())
            if not completed:
                continue
            if optimized:
                precision = "FP32" if method in COLD_FULL_METHODS else "FP64"
                label = label.replace(" (", f" {precision} (")
            sizes, times = zip(*completed)
            ax.plot(sizes, times, marker=marker, linestyle=line, color=color, ms=5, lw=1.7, label=label)
            if method in COLD_FULL_METHODS:
                unmatched = [(size, seconds) for size, seconds in completed if size in discrepant]
                if unmatched:
                    ax.scatter(*zip(*unmatched), s=26, facecolors="white", edgecolors=color, marker=marker, zorder=4)

        ylabel = "Wall time per sweep (s)" if per_sweep else "Wall time (s)"
        ax.set(xlabel="Number of spins, N", ylabel=ylabel, xscale="log", yscale="log", ylim=(low, high))
        sizes = sorted({size for points in timings.values() for size in points})
        ticks = (4, 6, 9, 12, 16, 18, 24, 30, 36, 48, 64, 100, 144, 256)
        if bond_dim == 2:
            ticks = (4, 6, 9, 12, 16, 20, 24, 36, 64, 100, 256, 576, 1024)
        ax.set_xticks([size for size in ticks if sizes[0] <= size <= sizes[-1]])
        ax.set_yticks(time_ticks)
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}") if per_sweep else ScalarFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(True, which="major", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)

        fig.legend(
            *ax.get_legend_handles_labels(), loc="lower center", ncol=2 if per_sweep else 3,
            fontsize=9, frameon=False,
        )
        title = "PEPS wall time per sweep" if per_sweep else "PEPS wall time by lattice size"
        fig.suptitle(f"{title}  ·  D = {bond_dim}", y=0.96, fontsize=16, fontweight="bold")
        subtitle = "Open Heisenberg model  ·  Float64  ·  Boundary bond cap = 16"
        if optimized:
            subtitle = "Open Heisenberg model  ·  Median of 4 sweeps" if d4_simple_timings else (
                "Open Heisenberg model  ·  FU median of 4 sweeps"
            )
        fig.text(0.5, 0.875, subtitle, ha="center", fontsize=10)
        if discrepant:
            fig.text(0.5, 0.095, "Open FU markers indicate a CPU–GPU energy gap > 0.001 per spin.",
                     ha="center", fontsize=9)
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
        return f"{name} ({hidden} hidden, {options['n_samples']} samples/update)"
    return f"{name} (D={options['bond_dim']})"


def _cpu_size_curves(rows, metric):
    runs = defaultdict(dict)
    field = "update_seconds_estimate" if metric == "runtime" else "energy_per_site"
    for row in rows:
        method = row["method"]
        if row["stage"] != "size" or method not in METHODS or method.endswith("-cuda"):
            continue
        if metric == "runtime" and (method == "exact" or row["status"] != "ok"):
            continue
        n_rows, n_cols = int(row["rows"]), int(row["cols"])
        if metric == "energy" and (n_rows, n_cols) == (3, 3):
            continue
        if not row.get(field):
            continue
        if (float(row["j1"]), float(row["j2"])) != (1.0, 0.5):
            continue
        value = float(row[field])
        if not isfinite(value) or (metric == "runtime" and value <= 0):
            continue
        options = json.loads(row["options"])
        if metric == "energy" and method in ("peps", "peps-full") and options["bond_dim"] == 2:
            continue
        n_sites = n_rows * n_cols
        key = _configuration_key(row, options)
        label = _cpu_series_label(method, options)
        if metric == "runtime" and method == "peps-simple-full" and not row.get("retained_sweeps"):
            steps = json.loads(row["step_times"])
            label = f"Quimb Simple → Full (D={options['bond_dim']}, {len(steps['su'])} SU + {len(steps['fu'])} FU)"
        if metric == "runtime" and method == "yastn" and options["steps_per_tau"] == 1:
            # The timing pass measures one sweep per time step with a 16-sweep target.
            value *= 4
            label = f"YASTN NTU (D={options['bond_dim']}, 16-sweep estimate)"
        configuration, samples = runs[method].setdefault((n_sites, label), (key, []))
        if configuration == key:
            samples.append(value)

    curves = defaultdict(lambda: defaultdict(list))
    for method, points in runs.items():
        for (n_sites, label), (_, samples) in points.items():
            curves[method][label].append((n_sites, median(samples)))
    return curves


def plot_size_and_energy(rows, *, timing_rows=(), netket_refinements=None):
    max_sites = 256
    ticks = (4, 6, 9, 12, 24, 36, 64, 100, max_sites)
    for metric, source, title, ylabel, scale in (
        ("runtime", timing_rows, "CPU runtime scaling", "Estimated update time (s)", "log"),
        ("energy", rows, "Energy scaling", "Energy per spin, E/N", "linear"),
    ):
        visible_rows = (
            row for row in source if int(row["rows"]) * int(row["cols"]) <= max_sites
        )
        curves = _cpu_size_curves(visible_rows, metric)
        if metric == "energy":
            refined = {n: energy for n, energy in (netket_refinements or {}).items() if n <= max_sites}
            if refined:
                netket = curves["netket-mc"]
                label = "NetKet Marshall (N hidden, 512 samples/update)"
                netket[label] = list((dict(netket[label]) | refined).items())
        sizes = [n for series in curves.values() for points in series.values() for n, _ in points]
        if not sizes:
            continue
        fig, ax = plt.subplots(figsize=(10.8, 5.7))
        for method, (_, color) in METHODS.items():
            for label, points in curves.get(method, {}).items():
                marker = "o"
                linestyle = "--" if method == "peps-simple-full" else "-"
                if method == "peps" and label.startswith("Quimb Simple Update (D=4"):
                    marker, linestyle = "D", ":"
                if method in ("peps-simple-full", "yastn"):
                    if label.endswith("(D=3)"):
                        marker = "P"
                    elif label.endswith("(D=4)"):
                        marker = "s"
                n_sites, values = zip(*sorted(points))
                ax.plot(
                    n_sites, values, marker=marker, linestyle=linestyle, ms=4, lw=1.5,
                    label=label, color=color,
                )
        ax.set(xlabel="Number of spins, N", ylabel=ylabel, xscale="log", yscale=scale)
        ax.set_xticks([
            n for n in ticks if min(sizes) <= n <= max(sizes)
            and (metric == "runtime" or n != 9 or n in sizes)
        ])
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.grid(True, which="major", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle(title, y=0.96, fontsize=16, fontweight="bold")
        fig.text(0.5, 0.875, "Open Heisenberg model  ·  J₁ = 1, J₂ = 0.5", ha="center", fontsize=10)
        # if metric == "runtime":
            # fig.text(0.5, 0.126, "Median step time × completed steps. SU and FU timed separately.",
            #          ha="center", fontsize=9)
        fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=9)
        fig.subplots_adjust(left=0.09, right=0.98, bottom=0.27 if metric == "runtime" else 0.24, top=0.82)
        fig.savefig(HERE / f"scaling-{metric}.png", dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--peps-wall-time-d4", action="store_true", help="redraw only the D = 4 PEPS timing plot")
    args = parser.parse_args()
    if args.peps_wall_time_d4 and any(read_d4_full_sweep_times()[0].values()):
        plot_peps_wall_time(read_rows("peps-d4-wall.csv", optional=True), bond_dims=(4,))
        return

    cpu_rows = read_rows("cpu.csv", optional=True) + read_rows("large.csv", optional=True)
    peps_rows = read_rows("peps-300s.csv", optional=True)
    cuda_rows = read_rows("cuda-extended.csv", optional=True) + read_rows("cuda.csv", optional=True)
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
    trained_d4_rows = read_rows("peps-su-cpu-d4-128-sweeps.csv", optional=True) + read_rows(
        "peps-su-cpu-d4-128-sweeps-extension.csv", optional=True
    )
    d4_su_rows = trained_d4_rows if any(row["energy_per_site"] for row in trained_d4_rows) else (
        read_rows("peps-su-cpu-d4-sizes.csv", optional=True)
        + [row for row in d4_wall_rows if row["method"] == "peps"]
    )
    warm_size_rows = read_rows("peps-simple-full-cpu-sizes.csv", optional=True)
    warm_refinement_rows = [
        row
        for sweeps in (36, 24)
        for row in read_rows(f"peps-simple-full-{sweeps}-sweeps.csv", optional=True)
        if row["status"] == "ok"
    ]
    pinned_yastn_files = ("step-times-yastn-pinned.csv", "step-times-yastn-anchor.csv")
    timing_rows = [
        row
        for path in sorted(DATA_DIR.glob("step-times-*.csv"))
        if path.name not in (
            *pinned_yastn_files, "step-times-yastn-matched.csv", "step-times-yastn-small-repeats.csv",
        )
        for row in read_rows(path.name)
    ]
    pinned_yastn = [
        row for file in pinned_yastn_files for row in read_rows(file, optional=True)
        if row["status"] == "ok"
    ]
    if pinned_yastn:
        timing_rows = [row for row in timing_rows if row["method"] != "yastn"] + pinned_yastn
    energy_rows = (
        read_screened_handoff_rows(warm_refinement_rows + warm_size_rows)
        + warm_refinement_rows + size_rows + d4_su_rows + warm_size_rows
        + read_warm_start_size_rows(archived_peps_rows)
        + [row for row in archived_full_rows if json.loads(row["options"])["bond_dim"] == 2]
    )
    tuned_rows = read_tuned_size_rows()
    tuned_methods = {row["method"] for row in tuned_rows}
    if tuned_methods:
        energy_rows = [row for row in energy_rows if row["method"] not in tuned_methods] + tuned_rows
    d3_rows = read_tuned_size_rows("d3-*.csv", bond_dim=3)
    energy_rows += d3_rows
    energy_rows += read_tuned_size_rows("accuracy-d4-*.csv", bond_dim=4)
    timed_tuned_rows = [row for row in tuned_rows if row.get("update_seconds_estimate")]
    tuned_timing_methods = {row["method"] for row in timed_tuned_rows}
    if tuned_timing_methods:
        timing_rows = [row for row in timing_rows if row["method"] not in tuned_timing_methods] + timed_tuned_rows
    timing_rows += [row for row in d3_rows if row.get("update_seconds_estimate")]
    if not args.peps_wall_time_d4:
        plot_size_and_energy(
            energy_rows,
            timing_rows=timing_rows, netket_refinements=read_netket_refinements(),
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
    wall_time_rows += [
        row
        for path in sorted(DATA_DIR.glob("peps-full-d4-four-sweeps*.csv"))
        for row in read_rows(path.name)
    ]
    wall_time_rows += read_rows("peps-full-d4-one-sweep.csv", optional=True)
    plot_peps_wall_time(
        d4_wall_rows + wall_time_rows + peps_rows + cuda_rows + cpu_rows,
        bond_dims=(4,) if args.peps_wall_time_d4 else (2, 4),
    )


if __name__ == "__main__":
    main()
