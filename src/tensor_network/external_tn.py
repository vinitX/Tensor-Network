"""Independent tensor-network benchmarks with TeNPy and YASTN."""

from functools import lru_cache
from itertools import combinations
from math import isfinite
from numbers import Integral, Real
from time import perf_counter
from typing import Literal

import numpy as np

from ._step_timing import StepObserver, time_step
from .models import Heisenberg2D, Site, SiteOrder
from .result import EnergyCheckpoint, GroundStateResult


def solve_tenpy(
    model: Heisenberg2D,
    *,
    bond_dim: int = 32,
    cutoff: float = 1e-10,
    max_sweeps: int = 12,
    tolerance: float = 1e-8,
    order: SiteOrder = "snake",
    seed: int = 0,
    max_trunc_err: float | None = None,
    step_observer: StepObserver | None = None,
) -> GroundStateResult:
    """Run U(1)-symmetric two-site DMRG on the flattened lattice.

    The conserved total S^z sector is 0 for even N and +1/2 for odd N.
    The seed controls the initial product configuration in that sector.
    ``max_trunc_err`` optionally sets TeNPy's truncation-error guard.
    """
    if model.n_sites < 3:
        raise ValueError("TeNPy two-site DMRG requires at least three sites")
    _validate_positive_integers(bond_dim=bond_dim, max_sweeps=max_sweeps)
    if not isfinite(cutoff) or cutoff < 0 or not isfinite(tolerance) or tolerance <= 0:
        raise ValueError("cutoff must be nonnegative and tolerance must be positive, both finite")
    if max_trunc_err is not None and (
        isinstance(max_trunc_err, bool)
        or not isinstance(max_trunc_err, Real)
        or not isfinite(max_trunc_err)
        or not 0 <= max_trunc_err <= 1
    ):
        raise ValueError("max_trunc_err must be between 0 and 1 or None")
    sites = model.ordered_sites(order)

    try:
        from tenpy.algorithms.dmrg import TwoSiteDMRGEngine
        from tenpy.models.lattice import Chain
        from tenpy.models.model import CouplingModel, MPOModel
        from tenpy.networks.mps import MPS
        from tenpy.networks.site import SpinHalfSite
    except ModuleNotFoundError as error:
        if error.name != "tenpy":
            raise
        raise ImportError("Run python -m pip install '.[tenpy]' from the repository root") from error

    start = perf_counter()
    indices = {site: i for i, site in enumerate(sites)}
    spin = SpinHalfSite(conserve="Sz")
    chain = Chain(model.n_sites, spin, bc="open", bc_MPS="finite")
    exchanges = CouplingModel(chain)
    for a, b, coupling in model.bonds:
        i, j = sorted((indices[a], indices[b]))
        exchanges.add_coupling_term(coupling, i, j, "Sz", "Sz")
        exchanges.add_coupling_term(coupling / 2, i, j, "Sp", "Sm", plus_hc=True)
    hamiltonian = MPOModel(chain, exchanges.calc_H_MPO(tol_zero=0.0))

    n_down = model.n_sites // 2
    labels = ["up"] * (model.n_sites - n_down) + ["down"] * n_down
    product = np.random.default_rng(seed).permutation(labels).tolist()
    initial = MPS.from_product_state(
        chain.mps_sites(), product, bc=chain.bc_MPS, unit_cell_width=chain.mps_unit_cell_width
    )
    options = {
        "mixer": True,
        "max_sweeps": max_sweeps,
        "min_sweeps": 2,
        "max_E_err": tolerance,
        "trunc_params": {"chi_max": bond_dim, "svd_min": cutoff},
    }
    if max_trunc_err is not None:
        options["max_trunc_err"] = max_trunc_err
    engine = TwoSiteDMRGEngine(initial, hamiltonian, options)
    if step_observer is not None:
        engine.run_iteration = time_step(engine.run_iteration, "dmrg", step_observer)
    _, state = engine.run()
    energy = float(np.real_if_close(hamiltonian.H_MPO.expectation_value(state)))
    return GroundStateResult(
        method="tenpy",
        energy=energy,
        n_sites=model.n_sites,
        elapsed_seconds=perf_counter() - start,
        state=state,
        site_order=sites,
        converged=bool(engine.is_converged()),
    )


def tenpy_spin_correlations(state) -> np.ndarray:
    """Return the spin-dot-spin correlation matrix in the MPS site order."""
    zz = state.correlation_function("Sz", "Sz", hermitian=True)
    pm = state.correlation_function("Sp", "Sm", hermitian=True)
    correlations = np.asarray((zz + pm).real)
    np.fill_diagonal(correlations, 0.75)
    return correlations


def solve_yastn(
    model: Heisenberg2D,
    *,
    bond_dim: int = 2,
    boundary_bond_dim: int = 16,
    steps_per_tau: int = 6,
    taus: tuple[float, ...] = (0.3, 0.1, 0.03, 0.01),
    seed: int = 0,
    regularized_fit: bool = False,
    energy_tolerance: float | None = None,
    device: Literal["cpu", "cuda"] = "cpu",
    step_observer: StepObserver | None = None,
) -> GroundStateResult:
    """Evolve a finite PEPS with neighborhood tensor updates in YASTN.

    Diagonal exchanges use a gate spanning a two-edge path. Energy is
    estimated with a separate boundary-MPS bond cap on the final state.
    ``regularized_fit`` uses YASTN's metric regularization, larger
    pseudoinverse cutoffs, EAT and SVD initializations, and eight fit iterations.
    With ``energy_tolerance``, two small changes in energy per spin over
    successive two-sweep blocks trigger the next smaller step in ``taus``.
    The tolerance is per sweep at the first time step and scales with tau.
    A final plateau or the per-stage sweep cap ends evolution. The result
    retains the measured checkpoint with the lowest energy.
    ``device="cuda"`` uses the optional PyTorch backend for both steps.
    """
    if min(model.rows, model.cols) < 2:
        raise ValueError("YASTN PEPS requires at least two rows and two columns")
    _validate_positive_integers(
        bond_dim=bond_dim, boundary_bond_dim=boundary_bond_dim, steps_per_tau=steps_per_tau
    )
    if not taus or any(not isfinite(tau) or tau <= 0 for tau in taus):
        raise ValueError("taus must contain finite positive time steps")
    if energy_tolerance is not None:
        if not isfinite(energy_tolerance) or energy_tolerance < 0:
            raise ValueError("energy_tolerance must be finite and nonnegative")
        if any(a <= b for a, b in zip(taus, taus[1:])):
            raise ValueError("Adaptive NTU time steps must decrease")
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be 'cpu' or 'cuda'")
    torch = None
    if device == "cuda":
        from .peps_gpu import _require_torch_cuda

        torch = _require_torch_cuda()
    spin, fpeps = _yastn_spin_api(device=device)

    if torch is not None:
        torch.cuda.synchronize()
    start = perf_counter()
    synchronize = torch.cuda.synchronize if torch is not None else None
    state, sweep = _make_yastn_sweep(
        model, spin, fpeps, bond_dim=bond_dim, seed=seed,
        regularized_fit=regularized_fit, step_observer=step_observer, synchronize=synchronize,
    )
    checkpoints = ()
    retained_sweeps = None
    if energy_tolerance is None:
        for tau in taus:
            for _ in range(steps_per_tau):
                sweep(tau)
        energy = _yastn_energy(model, state, boundary_bond_dim, spin, fpeps)
    else:
        def measure(candidate):
            return _yastn_energy(model, candidate, boundary_bond_dim, spin, fpeps) / model.n_sites

        state, best, sweeps, checkpoints = _evolve_yastn_adaptive(
            state, sweep, measure, taus, steps_per_tau, energy_tolerance,
        )
        energy = best * model.n_sites
        retained_sweeps = {"ntu": sweeps}

    if torch is not None:
        torch.cuda.synchronize()
    if not isfinite(energy):
        raise FloatingPointError("YASTN returned a non-finite energy")
    return GroundStateResult(
        method="yastn" if device == "cpu" else "yastn-cuda",
        energy=energy,
        n_sites=model.n_sites,
        elapsed_seconds=perf_counter() - start,
        state=state,
        site_order=model.sites,
        retained_sweeps=retained_sweeps,
        energy_checkpoints=checkpoints,
    )


def _make_yastn_sweep(
    model, spin, fpeps, *, bond_dim, seed, regularized_fit=False,
    step_observer=None, synchronize=None,
):
    geometry = fpeps.SquareLattice(dims=(model.rows, model.cols), boundary="obc")
    up, down = spin.vec_z(1), spin.vec_z(-1)
    angles = np.random.default_rng(seed).normal(scale=0.25, size=model.n_sites)
    vectors = {}
    for (row, col), angle in zip(model.sites, angles):
        first, second = (up, down) if (row + col) % 2 == 0 else (down, up)
        vectors[row, col] = np.cos(angle) * first + np.sin(angle) * second
    state = fpeps.product_peps(geometry, vectors)
    environment = fpeps.EnvNTU(state, which="NN")
    truncation = {"D_total": bond_dim, "tol": 1e-12}
    spin_ops = (spin.I(), spin.sz(), spin.sp(), spin.sm())
    fit_options = {"initialization": "SVD", "pinv_cutoffs": (1e-12, 1e-9), "max_iter": 4}
    if regularized_fit:
        fit_options.update(
            initialization="EAT_SVD", fix_metric=1,
            pinv_cutoffs=(1e-8, 1e-6, 1e-4), max_iter=8,
        )
    evolution_step = time_step(fpeps.evolution_step_, "ntu", step_observer, synchronize)

    @lru_cache(maxsize=1)
    def symmetric_gates(tau):
        local_gates = {
            coupling: fpeps.gates.gate_nn_Heisenberg(coupling, tau / 2, *spin_ops).G
            for coupling in {coupling for _, _, coupling in model.bonds}
        }
        gates = []
        for a, b, coupling in model.bonds:
            path = (a, b) if a[0] == b[0] or a[1] == b[1] else (a, (a[0], b[1]), b)
            gates.append(fpeps.Gate(local_gates[coupling], path))
        return gates + gates[::-1]

    def sweep(tau):
        evolution_step(environment, symmetric_gates(tau), opts_svd=truncation, **fit_options)

    return state, sweep


def _yastn_sweeps(model, schedule, spin, fpeps, **options):
    """Yield the current PEPS, which subsequent sweeps update in place."""
    state, sweep = _make_yastn_sweep(model, spin, fpeps, **options)
    yield 0.0, state
    for tau, steps_per_tau in schedule:
        for _ in range(steps_per_tau):
            sweep(tau)
            yield tau, state


def _evolve_yastn_adaptive(state, sweep, measure, taus, limit, tolerance):
    best = previous = measure(state)
    if not isfinite(best):
        raise FloatingPointError("YASTN returned a non-finite initial energy")
    best_state = state.copy()
    sweeps = best_sweep = 0
    beta = 0.0
    checkpoints = [EnergyCheckpoint("NTU", 0, taus[0], beta, best)]
    for stage, tau in enumerate(taus, 1):
        stable = 0
        per_sweep = tolerance * tau / taus[0]
        for offset in range(0, limit, 2):
            count = min(2, limit - offset)
            for _ in range(count):
                sweep(tau)
            sweeps += count
            beta += count * tau
            energy = measure(state)
            if not isfinite(energy):
                checkpoints.append(EnergyCheckpoint("NTU", sweeps, tau, beta, None, stage, "rejected"))
                return best_state, best, best_sweep, tuple(checkpoints)
            if energy < best:
                best_state, best, best_sweep = state.copy(), energy, sweeps
            stable = stable + 1 if abs(energy - previous) <= per_sweep * count else 0
            previous = energy
            plateau = stable >= 2
            decision = ("reduce_tau" if stage < len(taus) else "plateau") if plateau else None
            if not plateau and offset + count == limit:
                decision = "sweep_cap"
            checkpoints.append(EnergyCheckpoint("NTU", sweeps, tau, beta, energy, stage, decision))
            if plateau:
                break
        else:
            break
    return best_state, best, best_sweep, tuple(checkpoints)


def _yastn_energy(model, state, boundary_bond_dim, spin, fpeps):
    pairs = [(a, b) for a, b, _ in model.bonds]
    correlations = _yastn_pair_correlations(state, pairs, boundary_bond_dim, spin, fpeps)
    return sum(coupling * correlations[a, b] for a, b, coupling in model.bonds)


def yastn_spin_correlations(state, site_order: tuple[Site, ...], boundary_bond_dim: int) -> np.ndarray:
    """Return the boundary-contracted spin-dot-spin correlation matrix."""
    spin, fpeps = _yastn_spin_api(device=str(state[site_order[0]].device))
    _validate_positive_integers(boundary_bond_dim=boundary_bond_dim)
    indices = {site: i for i, site in enumerate(site_order)}
    pairs = list(combinations(sorted(site_order), 2))
    measured = _yastn_pair_correlations(state, pairs, boundary_bond_dim, spin, fpeps)
    correlations = np.eye(len(site_order)) * 0.75
    for (a, b), value in measured.items():
        i, j = indices[a], indices[b]
        correlations[i, j] = correlations[j, i] = value
    return correlations


def _yastn_pair_correlations(state, pairs, boundary_bond_dim, spin, fpeps):
    truncation = {"D_total": boundary_bond_dim, "tol": 1e-12}
    boundary = fpeps.EnvBoundaryMPS(state, truncation, setup="tb")
    opts = {"pairs": pairs, "dirn": "h", "opts_svd": truncation}
    xx = boundary.measure_2site(spin.sx(), spin.sx(), **opts)
    minus_yy = boundary.measure_2site(spin.isy(), spin.isy(), **opts)
    zz = boundary.measure_2site(spin.sz(), spin.sz(), **opts)
    values = [xx[pair] - minus_yy[pair] + zz[pair] for pair in pairs]
    if values and spin.config.backend.BACKEND_ID == "torch":
        import torch

        values = spin.config.backend.to_numpy(torch.stack(values))
    return dict(zip(pairs, map(float, np.real_if_close(values))))


def _yastn_spin_api(*, device: str = "cpu"):
    try:
        from yastn.operators import Spin12
        from yastn.tn import fpeps
    except ModuleNotFoundError as error:
        if error.name != "yastn":
            raise
        raise ImportError(
            "Install YASTN v2.0 with python -m pip install "
            "'yastn @ git+https://github.com/yastn/yastn.git@f006becc09fc76baeed4dee2536e349b73a2ca97'"
        ) from error
    backend = "torch" if device.startswith("cuda") else "np"
    return Spin12(sym="dense", backend=backend, default_device=device), fpeps


def _validate_positive_integers(**parameters: int) -> None:
    for name, value in parameters.items():
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
