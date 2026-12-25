"""Checks on the finance formulas, the circuits and the estimators."""
from math import exp

import numpy as np
import pytest
from qiskit.quantum_info import Operator, Statevector

from qae_finance import circuits, estimators
from qae_finance.market import Market, black_scholes_call, call_problem, cva, discretise

MARKET = Market()


@pytest.fixture(scope="module")
def problem():
    return call_problem(MARKET, strike=105.0, t=1.0, n_qubits=3)


def test_black_scholes_known_value():
    # Textbook case S=100, K=100, r=5%, vol=20%, T=1
    assert black_scholes_call(MARKET, 100.0, 1.0) == pytest.approx(10.4506, abs=1e-4)


@pytest.mark.parametrize("n", [2, 3, 5])
def test_discretisation_keeps_probability_and_forward(n):
    prices, probs = discretise(MARKET, 1.0, n)
    assert probs.sum() == pytest.approx(1.0)
    assert prices @ probs == pytest.approx(100 * exp(0.05))


def test_discretisation_converges_to_black_scholes():
    exact = black_scholes_call(MARKET, 105.0, 1.0)
    errors = [abs(exp(-0.05) * call_problem(MARKET, 105.0, 1.0, n).expectation - exact) for n in (2, 8)]
    assert errors[1] < 0.01 < errors[0]


def test_distribution_loading(problem):
    state = Statevector(circuits.load_distribution(problem.probs))
    np.testing.assert_allclose(state.probabilities(), problem.probs, atol=1e-10)


def test_a_operator_encodes_expectation(problem):
    state = Statevector(circuits.a_operator(problem))
    assert state.probabilities([3])[1] == pytest.approx(problem.amplitude, abs=1e-10)


@pytest.mark.parametrize("power", [1, 2, 5])
def test_grover_power_rotates_by_two_theta(problem, power):
    a_op = circuits.a_operator(problem)
    qc = circuits.amplified_circuit(a_op, power).remove_final_measurements(inplace=False)
    theta = np.arcsin(np.sqrt(problem.amplitude))
    assert Statevector(qc).probabilities([3])[1] == pytest.approx(np.sin((2 * power + 1) * theta) ** 2, abs=1e-9)


def test_controlled_grover_is_exactly_controlled_q(problem):
    a_op = circuits.a_operator(problem)
    q = Operator(circuits.grover_operator(a_op)).data
    cq = Operator(circuits.grover_operator(a_op, controlled=True)).data
    size = len(q)
    np.testing.assert_allclose(cq[:size, :size], np.eye(size), atol=1e-9)
    np.testing.assert_allclose(cq[size:, size:], q, atol=1e-9)


def test_inverse_qft_matrix():
    m = 3
    dim = 2**m
    dft = np.array([[np.exp(-2j * np.pi * x * y / dim) for x in range(dim)] for y in range(dim)]) / np.sqrt(dim)
    np.testing.assert_allclose(Operator(circuits.inverse_qft(m)).data, dft, atol=1e-9)


def test_mlae_recovers_amplitude(problem):
    powers = [0, 1, 2, 4, 8]
    hits, _ = estimators.measure_hits(circuits.a_operator(problem), powers, 400, estimators.make_backend(), seed=1)
    assert estimators.mlae(powers, hits[0], 400) == pytest.approx(problem.amplitude, abs=0.01)


def test_canonical_qae_lands_on_nearest_grid_points(problem):
    m = 5
    estimate, histogram = estimators.canonical_qae(
        circuits.a_operator(problem), m, 1000, estimators.make_backend(), seed=1)
    # Brassard et al. bound on the most likely outcomes
    bound = 2 * np.pi * np.sqrt(problem.amplitude * (1 - problem.amplitude)) / 2**m + (np.pi / 2**m) ** 2
    assert abs(estimate - problem.amplitude) <= bound
    assert sum(histogram.values()) == pytest.approx(1.0)


def test_noise_aware_fit_recovers_exact_synthetic_data():
    powers, shots, a, decay = np.array([0, 1, 2, 4, 8]), 10_000, 0.2, 0.05
    theta = np.arcsin(np.sqrt(a))
    signal = np.exp(-decay * (2 * powers + 1))
    hits = shots * (signal * np.sin((2 * powers + 1) * theta) ** 2 + (1 - signal) / 2)
    estimate, fitted = estimators.noise_aware_mlae(powers, hits, shots)
    assert estimate == pytest.approx(a, abs=0.003)
    assert fitted == pytest.approx(decay, rel=0.15)


def test_oracle_call_count():
    assert estimators.oracle_calls([0, 1, 2], 100) == 100 * (1 + 3 + 5)


def test_cva_constant_exposure():
    # One period, exposure 10, hazard 2%, recovery 40%
    assert cva([10.0], [1.0], 0.02, 0.4) == pytest.approx(0.6 * 10 * (1 - exp(-0.02)))
