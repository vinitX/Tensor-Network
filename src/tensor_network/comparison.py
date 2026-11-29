"""Optional neural-state and circuit comparisons for the Heisenberg model."""

from itertools import combinations
from math import isfinite
from numbers import Integral
from time import perf_counter
from typing import Literal

import numpy as np
import quimb as qu
from scipy.optimize import minimize

from ._step_timing import StepObserver
from .models import Heisenberg2D
from .result import GroundStateResult


def _netket():
    try:
        import netket
    except ModuleNotFoundError as error:
        if error.name != "netket":
            raise
        raise ImportError(
            "Install the NetKet backend with python -m pip install '.[netket]'"
        ) from error
    return netket


def _netket_hamiltonian(nk, model, hilbert):
    indices = {site: i for i, site in enumerate(model.sites)}
    terms = model.operator().build_local_terms()
    return nk.operator.LocalOperatorJax(
        hilbert,
        operators=list(terms.values()),
        acting_on=[tuple(indices[site] for site in pair) for pair in terms],
        mel_cutoff=0.0,
    )


def _marshall_visible_bias(nk, model):
    import jax.numpy as jnp

    random_bias = nk.models.RBM().visible_bias_init
    # On ±1 spin inputs this phase gives the Marshall sign up to a global phase.
    phase = np.array([-0.5j * np.pi if (row + col) % 2 == 0 else 0j for row, col in model.sites])

    def initialize(key, shape, dtype):
        return random_bias(key, shape, dtype) + jnp.asarray(phase, dtype=dtype)

    return initialize


def solve_netket(
    model: Heisenberg2D,
    *,
    iterations: int = 100,
    alpha: int = 1,
    learning_rate: float = 0.05,
    diagonal_shift: float = 0.01,
    n_samples: int | None = None,
    measurement_samples: int | None = None,
    chunk_size: int | None = None,
    initialization: Literal["random", "marshall"] = "random",
    max_sites: int = 16,
    seed: int = 0,
    step_observer: StepObserver | None = None,
) -> GroundStateResult:
    """Optimize a complex RBM with stochastic reconfiguration in the smallest |Sz| sector.

    The default sums exactly over the sector and uses the given site cap.
    Providing ``n_samples`` enables Metropolis exchange sampling for training.
    ``measurement_samples`` changes the sample count after training for the final
    energy and subsequent measurements on the returned state. NetKet may round
    counts to a multiple of its number of chains. ``chunk_size`` caps the number
    of samples that NetKet evaluates together to reduce peak memory.

    The Marshall initialization seeds the complex RBM with a checkerboard phase
    for an antiferromagnet. All parameters are trained on the original Hamiltonian.
    """
    if not isinstance(model, Heisenberg2D):
        raise ValueError("the NetKet backend expects a Heisenberg2D model")
    for name, value in (("iterations", iterations), ("alpha", alpha), ("max_sites", max_sites)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name, value in (("n_samples", n_samples), ("measurement_samples", measurement_samples)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, Integral) or value < 4):
            raise ValueError(f"{name} must be an integer of at least four")
    if measurement_samples is not None and n_samples is None:
        raise ValueError("measurement_samples requires sampled training via n_samples")
    if chunk_size is not None:
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, Integral) or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        if n_samples is None:
            raise ValueError("chunk_size requires sampled training via n_samples")
    if initialization not in ("random", "marshall"):
        raise ValueError("initialization must be 'random' or 'marshall'")
    for name, value in (("learning_rate", learning_rate), ("diagonal_shift", diagonal_shift)):
        if not isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if n_samples is None and model.n_sites > max_sites:
        raise ValueError(
            f"NetKet full summation is limited to {max_sites} sites for this run. "
            "Supply n_samples to use Monte Carlo sampling."
        )

    nk = _netket()
    start = perf_counter()
    hilbert = nk.hilbert.Spin(
        s=0.5,
        N=model.n_sites,
        total_sz=0.5 * (model.n_sites % 2),
        inverted_ordering=False,
    )
    hamiltonian = _netket_hamiltonian(nk, model, hilbert)
    rbm_options = {"alpha": alpha, "param_dtype": np.complex128}
    if initialization == "marshall":
        rbm_options["visible_bias_init"] = _marshall_visible_bias(nk, model)
    ansatz = nk.models.RBM(**rbm_options)
    if n_samples is None:
        state = nk.vqs.FullSumState(hilbert, ansatz, seed=seed)
    else:
        graph = nk.graph.Grid([model.rows, model.cols], pbc=False)
        sampler = nk.sampler.MetropolisExchange(
            hilbert, graph=graph, n_chains=min(16, n_samples // 4)
        )
        state = nk.vqs.MCState(sampler, ansatz, n_samples=n_samples, chunk_size=chunk_size, seed=seed)

    driver = nk.driver.VMC(
        hamiltonian,
        nk.optimizer.Sgd(learning_rate=learning_rate),
        variational_state=state,
        preconditioner=nk.optimizer.SR(diag_shift=diagonal_shift, holomorphic=False),
    )
    if step_observer is None:
        driver.run(n_iter=iterations, show_progress=False)
    else:
        import jax

        class IterationTimer(nk.callbacks.AbstractCallback):
            step: int | None = None
            started: float = 0.0

            def on_step_start(self, step, log_data, driver):
                if step != self.step:
                    jax.block_until_ready(driver.state.parameters)
                    self.started = perf_counter()
                    self.step = step

            def on_step_end(self, step, log_data, driver):
                jax.block_until_ready(driver.state.parameters)
                step_observer("nqs", perf_counter() - self.started)

        driver.run(n_iter=iterations, show_progress=False, callback=IterationTimer())
    if measurement_samples is not None:
        state.n_samples = measurement_samples
    stats = state.expect(hamiltonian)
    energy = float(np.real(stats.mean))
    if not isfinite(energy):
        raise FloatingPointError("NetKet returned a non-finite energy")
    standard_error = None
    if n_samples is not None and isfinite(stats.error_of_mean):
        standard_error = float(stats.error_of_mean)
    return GroundStateResult(
        method="netket",
        energy=energy,
        n_sites=model.n_sites,
        elapsed_seconds=perf_counter() - start,
        state=state,
        site_order=model.sites,
        energy_standard_error=standard_error,
    )


def netket_spin_correlations(state) -> np.ndarray:
    """Measure all spin-dot-spin correlations in a NetKet variational state."""
    nk = _netket()
    n_sites = state.hilbert.size
    exchange = np.asarray(qu.ham_heis(2, cyclic=False))
    correlations = np.eye(n_sites) * 0.75
    for i, j in combinations(range(n_sites), 2):
        operator = nk.operator.LocalOperatorJax(
            state.hilbert, operators=[exchange], acting_on=[(i, j)], mel_cutoff=0.0
        )
        correlations[i, j] = correlations[j, i] = float(np.real(state.expect(operator).mean))
    return correlations


def solve_qiskit(
    model: Heisenberg2D,
    *,
    reps: int = 2,
    max_iterations: int = 100,
    max_sites: int = 12,
    seed: int = 0,
) -> GroundStateResult:
    """Optimize a Qiskit Hamiltonian variational ansatz using exact statevectors.

    Each repetition evolves disjoint exchange bonds in direction/parity
    layers, with a staggered Z layer allowing mixing of total-spin sectors.
    The returned statevector is in the package's row-major spin basis.
    """
    if not isinstance(model, Heisenberg2D):
        raise ValueError("the Qiskit exchange ansatz expects a Heisenberg2D model")
    for name, value in (("reps", reps), ("max_iterations", max_iterations), ("max_sites", max_sites)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if model.n_sites > max_sites:
        raise ValueError(f"Qiskit statevector optimization is limited to {max_sites} sites for this run")

    try:
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import hamiltonian_variational_ansatz
        from qiskit.quantum_info import SparsePauliOp, Statevector
    except ModuleNotFoundError as error:
        if error.name != "qiskit":
            raise
        raise ImportError(
            "Install the Qiskit backend with python -m pip install '.[qiskit]'"
        ) from error

    start = perf_counter()
    n_sites = model.n_sites
    # Qiskit stores qubit 0 as the least significant bit. Map the first
    # lattice site to the most significant bit just as the sparse solver does.
    qubits = {site: n_sites - 1 - i for i, site in enumerate(model.sites)}
    bond_layers = {}
    for a, b, coupling in model.bonds:
        dr, dc = b[0] - a[0], b[1] - a[1]
        bond_parity = a[0 if dr else 1] % 2
        layer = bond_layers.setdefault((dr, dc, bond_parity), [])
        layer.extend(
            (pauli, [qubits[a], qubits[b]], coupling / 4) for pauli in ("XX", "YY", "ZZ")
        )

    exchange_layers = [
        SparsePauliOp.from_sparse_list(terms, num_qubits=n_sites)
        for terms in bond_layers.values()
    ]
    hamiltonian = SparsePauliOp.sum(exchange_layers)
    if model.j2 > abs(model.j1):
        # Adjacent diagonal sites must have opposite signs when J2 dominates.
        axis = 1 if model.cols % 2 == 0 else 0
        spin_parity = {site: site[axis] % 2 for site in model.sites}
    else:
        spin_parity = {site: sum(site) % 2 for site in model.sites}
    # On an odd-width striped rectangle, balance the pattern to the smallest
    # |Sz| sector, which contains a ground-state representative.
    down_sites = sorted(model.sites, key=spin_parity.__getitem__, reverse=True)[: n_sites // 2]
    staggered_z = SparsePauliOp.from_sparse_list(
        [("Z", [qubit], (-1.0) ** spin_parity[site]) for site, qubit in qubits.items()],
        num_qubits=n_sites,
    )
    circuit = QuantumCircuit(n_sites)
    for site in down_sites:
        circuit.x(qubits[site])
    circuit.compose(
        hamiltonian_variational_ansatz([*exchange_layers, staggered_z], reps=reps), inplace=True
    )

    def objective(parameters):
        state = Statevector.from_instruction(circuit.assign_parameters(parameters))
        return float(np.real(state.expectation_value(hamiltonian)))

    initial = np.random.default_rng(seed).normal(scale=0.1, size=circuit.num_parameters)
    optimum = minimize(
        objective, initial, method="L-BFGS-B", options={"maxiter": max_iterations}
    )
    if not isfinite(optimum.fun):
        raise FloatingPointError("Qiskit returned a non-finite energy")
    state = Statevector.from_instruction(circuit.assign_parameters(optimum.x))
    return GroundStateResult(
        method="qiskit",
        energy=float(optimum.fun),
        n_sites=model.n_sites,
        elapsed_seconds=perf_counter() - start,
        state=np.asarray(state.data),
        site_order=model.sites,
        converged=bool(optimum.success),
    )
