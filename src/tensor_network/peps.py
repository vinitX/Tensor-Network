"""Finite PEPS ground-state solver using Quimb's update algorithms."""

from math import isfinite
from numbers import Integral
from time import perf_counter
from typing import Literal

from quimb.tensor import LocalHam2D, PEPS, SimpleUpdate

from ._step_timing import StepObserver, time_step
from .models import Heisenberg2D
from .peps_measurement import _boundary_expectation
from .result import EnergyCheckpoint, GroundStateResult


_DEFAULT_TAUS = (0.3, 0.1, 0.03, 0.01)
_REFINEMENT_TAUS = (0.1, 0.03, 0.01)


def _validate_peps_inputs(
    model: Heisenberg2D,
    bond_dim: int,
    boundary_bond_dim: int,
    steps_per_tau: int,
    taus: tuple[float, ...],
) -> None:
    if model.rows < 2 or model.cols < 2:
        raise ValueError("PEPS requires at least two rows and two columns.")
    for name, value in (
        ("bond_dim", bond_dim),
        ("boundary_bond_dim", boundary_bond_dim),
        ("steps_per_tau", steps_per_tau),
    ):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if not taus or any(not isfinite(tau) or tau <= 0 for tau in taus):
        raise ValueError("taus must contain finite positive time steps.")


def _make_simple_update(
    state: PEPS,
    hamiltonian: LocalHam2D,
    *,
    bond_dim: int,
    step_observer: StepObserver | None = None,
    synchronize=None,
) -> SimpleUpdate:
    solver = SimpleUpdate(
        state,
        hamiltonian,
        D=int(bond_dim),
        ordering="sort",
        compute_energy_final=False,
        progbar=False,
    )
    if step_observer is not None:
        solver.sweep = time_step(solver.sweep, "su", step_observer, synchronize)
    return solver


def _quimb_checkpoints(solver, stages, stride):
    yield 0.0, 0, solver.state
    for tau, count in stages:
        for offset in range(0, count, stride):
            block = min(stride, count - offset)
            previous = solver._n
            solver.evolve(block, tau=tau)
            if solver._n - previous != block:
                raise RuntimeError("Quimb stopped before the next energy checkpoint")
            yield tau, block, solver.state


def _evolve_monitored(solver, stages, read_energy, *, plateau=None, max_increase=None, observe=None):
    """Return the retained state, its total energy, and its completed sweeps."""
    sweeps = stable = 0
    previous = previous_tau = None
    for tau, count, candidate in _quimb_checkpoints(solver, stages, 4 if plateau is not None else 2):
        energy = read_energy(candidate)
        rejected = previous is not None and max_increase is not None and (
            not isfinite(energy) or energy - previous > max_increase
        )
        if observe is not None:
            observe(tau, count, energy, rejected)
        if rejected:
            break
        if not isfinite(energy):
            raise FloatingPointError("PEPS returned a non-finite checkpoint energy")
        if previous is not None and plateau is not None:
            if tau != previous_tau:
                stable = 0
            stable = stable + 1 if abs(energy - previous) <= plateau else 0
        state = candidate.copy(deep=True) if max_increase is not None else candidate
        previous, previous_tau = energy, tau
        sweeps += count
        if stable >= 2:
            break
    return state, previous, sweeps


def _adaptive_simple_warmup(initial, hamiltonian, read_energy, *, bond_dim, taus, limit,
                            minimum, tolerance, n_sites, step_observer, checkpoints):
    initial_energy = read_energy(initial) / n_sites
    if not isfinite(initial_energy):
        raise FloatingPointError("Simple Update returned a non-finite initial energy")
    for attempt, tau in enumerate(taus, 1):
        per_sweep = tolerance * tau / taus[0]
        solver = _make_simple_update(
            initial.copy(deep=True), hamiltonian, bond_dim=bond_dim, step_observer=step_observer,
        )
        previous, stable = initial_energy, 0
        checkpoints.append(EnergyCheckpoint("SU", 0, tau, 0.0, previous, attempt))
        states = _quimb_checkpoints(solver, ((tau, limit),), 1)
        next(states)
        for sweeps, (_, _, state) in enumerate(states, 1):
            energy = read_energy(state) / n_sites
            if not isfinite(energy):
                raise FloatingPointError("Simple Update returned a non-finite checkpoint energy")
            stable = stable + 1 if abs(energy - previous) <= per_sweep else 0
            plateau = stable >= 2
            retry = plateau and sweeps < minimum and attempt < len(taus)
            handoff = sweeps == limit or (plateau and sweeps >= minimum)
            decision = "retry" if retry else "handoff" if handoff else None
            checkpoints.append(EnergyCheckpoint("SU", sweeps, tau, sweeps * tau, energy, attempt, decision))
            if retry:
                break
            if handoff:
                return state, sweeps
            previous = energy
    raise RuntimeError("Simple Update exhausted its warm-up schedule")


def _evolve_peps_simple(
    state: PEPS,
    hamiltonian: LocalHam2D,
    *,
    bond_dim: int,
    steps_per_tau: int,
    taus: tuple[float, ...],
    step_observer: StepObserver | None = None,
    synchronize=None,
) -> PEPS:
    solver = _make_simple_update(
        state, hamiltonian, bond_dim=bond_dim, step_observer=step_observer, synchronize=synchronize,
    )
    for tau in taus:
        solver.evolve(steps_per_tau, tau=tau)
    return solver.state


def solve_peps(
    model: Heisenberg2D,
    *,
    bond_dim: int = 2,
    boundary_bond_dim: int = 16,
    steps_per_tau: int | None = None,
    taus: tuple[float, ...] | None = None,
    seed: int = 0,
    update: Literal["simple", "full", "simple-full"] = "simple",
    full_update_environment_bond_dim: int = 16,
    full_update_environment_refresh: Literal["term", "group"] = "term",
    full_update_fit_steps: int = 4,
    full_update_contract_optimize: str = "greedy",
    warmup_steps_per_tau: int = 16,
    warmup_taus: tuple[float, ...] = _DEFAULT_TAUS,
    warmup_energy_tolerance: float | None = None,
    warmup_min_sweeps: int | None = None,
    full_update_max_energy_increase: float | None = None,
    device: Literal["cpu", "cuda"] = "cpu",
    cuda_precision: Literal["float64", "float32"] = "float64",
    step_observer: StepObserver | None = None,
) -> GroundStateResult:
    """Evolve a finite open PEPS on a rectangle of at least 2 × 2 sites.

    ``bond_dim`` controls the PEPS during imaginary-time evolution.
    ``boundary_bond_dim`` controls the approximate contraction used to
    estimate total energy on the final state. Each time step in ``taus``
    is used for ``steps_per_tau`` sweeps (20 for simple update and 4 for
    full update by default). With ``update="simple-full"``, the simple
    update prepares a PEPS using ``warmup_taus`` and ``warmup_steps_per_tau``.
    Full update then refines that state with ``taus``, which defaults to
    (0.1, 0.03, 0.01) in this mode. Full update uses a separate environment
    bond dimension and local fit budget during optimization. With
    ``full_update_environment_refresh="group"``, Quimb reuses the boundary
    environment within groups of gates on disjoint site pairs.
    ``full_update_contract_optimize`` selects the contraction-path search
    for the local fits and energy measurements in Full Update modes.

    ``warmup_energy_tolerance`` ends the SU warm-up after two successive
    four-sweep blocks at the same time step change energy per spin by at
    most this amount. ``full_update_max_energy_increase`` checks FU every
    two sweeps and returns the preceding state if the increase exceeds
    this per-spin threshold.

    With ``warmup_min_sweeps``, SU checks energy after each sweep. Two
    small successive changes before the minimum restart from the initial
    tensors at the next step in ``warmup_taus``. At or after the minimum,
    they trigger FU. The tolerance scales with tau. Each attempt has a
    ``warmup_steps_per_tau`` cap.

    ``device="cuda"`` requires CUDA-enabled PyTorch. For a hybrid run, the
    warm-up uses CPU and the Full Update and energy contraction use CUDA.
    The result state uses NumPy for shared measurement routines.
    """
    if update not in ("simple", "full", "simple-full"):
        raise ValueError("update must be 'simple', 'full', or 'simple-full'")
    if steps_per_tau is None:
        steps_per_tau = 20 if update == "simple" else 4
    if taus is None:
        taus = _REFINEMENT_TAUS if update == "simple-full" else _DEFAULT_TAUS
    _validate_peps_inputs(model, bond_dim, boundary_bond_dim, steps_per_tau, taus)
    if update == "simple-full":
        _validate_peps_inputs(model, bond_dim, boundary_bond_dim, warmup_steps_per_tau, warmup_taus)
    for name, tolerance in (
        ("warmup_energy_tolerance", warmup_energy_tolerance),
        ("full_update_max_energy_increase", full_update_max_energy_increase),
    ):
        if tolerance is not None and (not isfinite(tolerance) or tolerance < 0):
            raise ValueError(f"{name} must be finite and nonnegative.")
    if warmup_energy_tolerance is not None and update != "simple-full":
        raise ValueError("warmup_energy_tolerance requires update='simple-full'.")
    if warmup_min_sweeps is not None and (
        warmup_energy_tolerance is None or isinstance(warmup_min_sweeps, bool)
        or not isinstance(warmup_min_sweeps, Integral) or not 1 <= warmup_min_sweeps <= warmup_steps_per_tau
    ):
        raise ValueError("warmup_min_sweeps requires an energy tolerance and must be within the warm-up cap.")
    if warmup_min_sweeps is not None and any(a <= b for a, b in zip(warmup_taus, warmup_taus[1:])):
        raise ValueError("Adaptive warm-up time steps must decrease.")
    if full_update_max_energy_increase is not None and update == "simple":
        raise ValueError("full_update_max_energy_increase requires Full Update.")
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be 'cpu' or 'cuda'")
    if cuda_precision not in ("float64", "float32"):
        raise ValueError("precision must be 'float64' or 'float32'")

    torch = None
    if device == "cuda":
        from .peps_gpu import _require_torch_cuda

        torch = _require_torch_cuda()
        torch.cuda.synchronize()

    start = perf_counter()
    hamiltonian = model.peps_hamiltonian()
    state = PEPS.rand(model.rows, model.cols, bond_dim=int(bond_dim), seed=seed)
    retained_sweeps = {}
    checkpoints = []
    energy = None
    optimize = "greedy"
    if update != "simple":
        from .peps_full import _full_update_optimizer

        optimize = _full_update_optimizer(full_update_contract_optimize)

    def read_energy(candidate):
        return float(_boundary_expectation(candidate, hamiltonian.terms, boundary_bond_dim, optimize=optimize))

    if update == "simple-full":
        if warmup_energy_tolerance is None:
            state = _evolve_peps_simple(
                state, hamiltonian, bond_dim=bond_dim,
                steps_per_tau=warmup_steps_per_tau, taus=warmup_taus,
                step_observer=step_observer,
            )
        elif warmup_min_sweeps is not None:
            state, retained_sweeps["su"] = _adaptive_simple_warmup(
                state, hamiltonian, read_energy, bond_dim=bond_dim, taus=warmup_taus,
                limit=warmup_steps_per_tau, minimum=warmup_min_sweeps, tolerance=warmup_energy_tolerance,
                n_sites=model.n_sites, step_observer=step_observer, checkpoints=checkpoints,
            )
        else:
            su = _make_simple_update(state, hamiltonian, bond_dim=bond_dim, step_observer=step_observer)
            state, _, retained_sweeps["su"] = _evolve_monitored(
                su, ((tau, warmup_steps_per_tau) for tau in warmup_taus), read_energy,
                plateau=warmup_energy_tolerance * model.n_sites,
            )
    if torch is not None:
        def to_cuda(array):
            return torch.as_tensor(array, dtype=getattr(torch, cuda_precision), device="cuda")

        state.apply_to_arrays(to_cuda)
        hamiltonian.apply_to_arrays(to_cuda)
    synchronize = torch.cuda.synchronize if torch is not None else None
    if update == "simple":
        state = _evolve_peps_simple(
            state, hamiltonian, bond_dim=bond_dim, steps_per_tau=steps_per_tau, taus=taus,
            step_observer=step_observer, synchronize=synchronize,
        )
    else:
        from .peps_full import _make_full_update, evolve_peps_full

        options = dict(
            bond_dim=bond_dim,
            environment_bond_dim=full_update_environment_bond_dim,
            environment_refresh=full_update_environment_refresh,
            fit_steps=full_update_fit_steps,
            contract_optimize=optimize,
            step_observer=step_observer, synchronize=synchronize,
        )
        if full_update_max_energy_increase is None:
            state = evolve_peps_full(state, hamiltonian, steps_per_tau=steps_per_tau, taus=taus, **options)
        else:
            fu = _make_full_update(state, hamiltonian, **options)
            fu_sweeps, beta = 0, 0.0

            def observe(tau, count, total, rejected):
                nonlocal fu_sweeps, beta
                fu_sweeps += count
                beta += count * tau
                checkpoints.append(EnergyCheckpoint(
                    "FU", fu_sweeps, tau, beta, total / model.n_sites if isfinite(total) else None,
                    decision="rejected" if rejected else None,
                ))

            state, energy, retained_sweeps["fu"] = _evolve_monitored(
                fu, ((tau, steps_per_tau) for tau in taus), read_energy,
                max_increase=full_update_max_energy_increase * model.n_sites,
                observe=observe if warmup_min_sweeps is not None else None,
            )

    if energy is None:
        energy = read_energy(state)
    if not isfinite(energy):
        raise FloatingPointError("PEPS returned a non-finite energy.")
    method = "peps" if update == "simple" else f"peps-{update}"
    if torch is not None:
        state.apply_to_arrays(lambda tensor: tensor.cpu().numpy())
        torch.cuda.synchronize()
        method += "-cuda"
    return GroundStateResult(
        method=method,
        energy=energy,
        n_sites=model.n_sites,
        elapsed_seconds=perf_counter() - start,
        state=state,
        site_order=model.sites,
        retained_sweeps=retained_sweeps or None,
        energy_checkpoints=tuple(checkpoints),
    )
