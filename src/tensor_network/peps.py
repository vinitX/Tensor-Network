"""Finite PEPS ground-state solver using Quimb's update algorithms."""

from math import isfinite
from numbers import Integral
from time import perf_counter
from typing import Literal

from quimb.tensor import LocalHam2D, PEPS, SimpleUpdate

from ._step_timing import StepObserver, time_step
from .models import Heisenberg2D
from .peps_measurement import _boundary_expectation
from .result import GroundStateResult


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
) -> SimpleUpdate:
    return SimpleUpdate(
        state,
        hamiltonian,
        D=int(bond_dim),
        ordering="sort",
        compute_energy_final=False,
        progbar=False,
    )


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
    solver = _make_simple_update(state, hamiltonian, bond_dim=bond_dim)
    if step_observer is not None:
        solver.sweep = time_step(solver.sweep, "su", step_observer, synchronize)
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
    warmup_steps_per_tau: int = 16,
    warmup_taus: tuple[float, ...] = _DEFAULT_TAUS,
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
    if update == "simple-full":
        state = _evolve_peps_simple(
            state, hamiltonian, bond_dim=bond_dim,
            steps_per_tau=warmup_steps_per_tau, taus=warmup_taus,
            step_observer=step_observer,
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
        from .peps_full import evolve_peps_full

        state = evolve_peps_full(
            state, hamiltonian, bond_dim=bond_dim,
            environment_bond_dim=full_update_environment_bond_dim,
            environment_refresh=full_update_environment_refresh,
            steps_per_tau=steps_per_tau, taus=taus, fit_steps=full_update_fit_steps,
            step_observer=step_observer, synchronize=synchronize,
        )

    energy = float(_boundary_expectation(state, hamiltonian.terms, boundary_bond_dim))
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
    )
