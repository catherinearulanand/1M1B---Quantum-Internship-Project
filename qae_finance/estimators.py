"""Run the circuits and turn measurement counts into estimates of the amplitude a."""
import numpy as np
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

from .circuits import amplified_circuit, qpe_circuit

BASIS = ["rz", "sx", "x", "cx"]


def make_backend(two_qubit_error: float = 0.0) -> AerSimulator:
    """Ideal simulator, or one with depolarising noise (one-qubit error = 1/10 of CX error)."""
    if two_qubit_error == 0:
        return AerSimulator()
    noise = NoiseModel(basis_gates=BASIS)
    noise.add_all_qubit_quantum_error(depolarizing_error(two_qubit_error, 2), ["cx"])
    noise.add_all_qubit_quantum_error(depolarizing_error(two_qubit_error / 10, 1), ["sx", "x"])
    return AerSimulator(noise_model=noise)


def measure_hits(a_op, powers, shots, backend, seed, repeats=1):
    """Hits (payoff qubit = 1) for each Grover power; array of shape (repeats, len(powers)).

    Each circuit runs once with shots*repeats shots. Shots are independent, so splitting
    the shot-by-shot memory gives `repeats` independent experiments.
    """
    circuits = transpile([amplified_circuit(a_op, k) for k in powers],
                         basis_gates=BASIS, optimization_level=1, seed_transpiler=7)
    result = backend.run(circuits, shots=shots * repeats, memory=True, seed_simulator=seed).result()
    hits = [np.array(result.get_memory(i), dtype=int).reshape(repeats, shots).sum(axis=1)
            for i in range(len(powers))]
    return np.stack(hits, axis=1), circuits


def oracle_calls(powers, shots) -> int:
    """Uses of A or A^dagger. Q contains two of them, so power k costs 2k + 1."""
    return int(sum(shots * (2 * k + 1) for k in powers))


def _log_likelihood(theta, powers, hits, shots, decay=0.0):
    powers = np.asarray(powers)
    ideal = np.sin((2 * powers + 1) * theta[..., None]) ** 2
    signal = np.exp(-decay * (2 * powers + 1))
    p = np.clip(signal * ideal + (1 - signal) * 0.5, 1e-12, 1 - 1e-12)
    return (hits * np.log(p) + (shots - hits) * np.log(1 - p)).sum(axis=-1)


def _maximise(powers, hits, shots, decay):
    """Grid search over theta, then two zooms around the best point."""
    lo, hi = 0.0, np.pi / 2
    points = max(2000, 80 * (2 * max(powers) + 1))
    for _ in range(3):
        grid = np.linspace(lo, hi, points)
        values = _log_likelihood(grid, powers, hits, shots, decay)
        best, step = int(np.argmax(values)), grid[1] - grid[0]
        lo, hi = max(0.0, grid[best] - 2 * step), min(np.pi / 2, grid[best] + 2 * step)
        points = 400
    return grid[best], values[best]


def mlae(powers, hits, shots) -> float:
    """Maximum likelihood amplitude estimation (Suzuki et al., 2020)."""
    theta, _ = _maximise(powers, hits, shots, 0.0)
    return float(np.sin(theta) ** 2)


def noise_aware_mlae(powers, hits, shots, decays=None):
    """MLAE that also fits how fast noise washes the signal out towards 1/2.

    Depolarising noise turns p_k into e^{-d(2k+1)} p_k + (1 - e^{-d(2k+1)})/2. The decay d
    is unknown, so it is estimated together with theta. Returns (amplitude, decay).
    """
    if decays is None:
        decays = np.concatenate([[0.0], np.geomspace(1e-4, 0.5, 60)])
    fits = [(*_maximise(powers, hits, shots, d), d) for d in decays]
    theta, _, decay = max(fits, key=lambda fit: fit[1])
    return float(np.sin(theta) ** 2), float(decay)


def canonical_qae(a_op, m, shots, backend, seed):
    """Phase estimation version. Returns (estimate, {amplitude: measured probability})."""
    circuit = transpile(qpe_circuit(a_op, m), basis_gates=BASIS, optimization_level=1, seed_transpiler=7)
    counts = backend.run(circuit, shots=shots, seed_simulator=seed).result().get_counts()
    histogram = {}
    for bits, count in counts.items():
        # y and 2^m - y are the +theta and -theta eigenvalues of Q: the same amplitude.
        amplitude = round(float(np.sin(np.pi * int(bits, 2) / 2**m) ** 2), 12)
        histogram[amplitude] = histogram.get(amplitude, 0) + count / shots
    return max(histogram, key=histogram.get), dict(sorted(histogram.items()))


def classical_monte_carlo(problem, samples, repeats, seed) -> np.ndarray:
    """Plain Monte Carlo on the same discrete problem. One sample = one use of the model."""
    rng = np.random.default_rng(seed)
    out = np.empty(repeats)
    for r in range(repeats):
        counts = rng.multinomial(samples, problem.probs)
        out[r] = counts @ problem.scaled_payoff / samples
    return out
