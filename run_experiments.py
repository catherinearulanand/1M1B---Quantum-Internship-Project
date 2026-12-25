"""Run every experiment and write the numbers and figures to results/.

Usage: python run_experiments.py      (well under a minute, fixed seeds)
"""
import json
from math import exp
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from qae_finance import circuits, estimators
from qae_finance.market import (Market, black_scholes_call, call_problem, cva,
                                forward_exposure_strike)

OUT = Path(__file__).parent / "results"
BLUE, ORANGE, AQUA, INK, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({
    "figure.dpi": 160, "font.size": 11, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e8e8e8", "axes.axisbelow": True, "legend.frameon": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
})

MARKET, STRIKE, MATURITY, N_QUBITS = Market(), 105.0, 1.0, 3
DISCOUNT = exp(-MARKET.rate * MATURITY)


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def rmse(estimates, truth):
    return float(np.sqrt(np.mean((np.asarray(estimates) - truth) ** 2)))


def experiment_setup(problem, a_op):
    """Distribution, payoff and circuit diagrams."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    labels = [f"{p:.0f}" for p in problem.prices]
    axes[0].bar(labels, problem.probs, color=BLUE, width=0.7)
    axes[0].set(title="Price distribution on 3 qubits", xlabel="Average price in bin", ylabel="Probability")
    axes[1].bar(labels, problem.payoff, color=ORANGE, width=0.7)
    axes[1].set(title=f"Call payoff, strike {STRIKE:.0f}", xlabel="Average price in bin", ylabel="Payoff")
    for ax in axes:
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "01_distribution_and_payoff.png")

    save(a_op.draw("mpl", fold=-1), "02_circuit_A.png")
    save(circuits.grover_operator(a_op).draw("mpl", fold=16), "03_circuit_grover.png")

    # Block view of the phase estimation circuit: gates kept as boxes for readability.
    from qiskit import QuantumCircuit
    from qiskit.circuit import Gate
    m, size = 4, a_op.num_qubits
    block = QuantumCircuit(size + m, m)
    block.append(Gate("A", size, []), range(size))
    block.h(range(size, size + m))
    for j in range(m):
        block.append(Gate(f"controlled Q^{2**j}", size + 1, []), list(range(size)) + [size + j])
    block.append(Gate("inverse QFT", m, []), range(size, size + m))
    block.measure(range(size, size + m), range(m))
    save(block.draw("mpl", fold=-1), "04_circuit_qpe.png")


def experiment_canonical(problem, a_op, backend):
    """Phase estimation histogram and its price estimate for m = 3..6."""
    rows, last = [], None
    for m in (3, 4, 5, 6):
        estimate, histogram = estimators.canonical_qae(a_op, m, 2000, backend, seed=11)
        rows.append({"evaluation_qubits": m, "price": estimate * problem.scale * DISCOUNT,
                     "top_probability": histogram[estimate]})
        last = histogram
    x = np.array(list(last)) * problem.scale * DISCOUNT
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.bar(x, list(last.values()), width=0.35, color=BLUE)
    truth = problem.expectation * DISCOUNT
    ax.axvline(truth, color=ORANGE, lw=2)
    ax.annotate(f"exact on 3 qubits: {truth:.2f}", (truth, max(last.values())), xytext=(12, -4),
                textcoords="offset points", color=INK)
    ax.set(title="Phase estimation, 6 evaluation qubits, 2,000 shots", xlabel="Option price",
           ylabel="Measured probability", xlim=(0, 25))
    ax.grid(axis="x", visible=False)
    save(fig, "05_canonical_histogram.png")
    return rows


def experiment_convergence(problem, a_op, backend, shots=100, repeats=200):
    """RMSE of the price against the number of model calls: MLAE vs Monte Carlo."""
    all_powers = [0] + [2**j for j in range(7)]
    hits, _ = estimators.measure_hits(a_op, all_powers, shots, backend, seed=21, repeats=repeats)
    to_price = problem.scale * DISCOUNT
    rows = []
    for stop in range(1, len(all_powers) + 1):
        powers = all_powers[:stop]
        calls = estimators.oracle_calls(powers, shots)
        quantum = [estimators.mlae(powers, h[:stop], shots) for h in hits]
        classical = estimators.classical_monte_carlo(problem, calls, repeats, seed=100 + stop)
        rows.append({"max_power": powers[-1], "calls": calls,
                     "rmse_quantum": rmse(quantum, problem.amplitude) * to_price,
                     "rmse_monte_carlo": rmse(classical, problem.amplitude) * to_price})
    calls = np.array([r["calls"] for r in rows])
    q, c = (np.array([r[k] for r in rows]) for k in ("rmse_quantum", "rmse_monte_carlo"))
    slopes = {"quantum": float(np.polyfit(np.log(calls[2:]), np.log(q[2:]), 1)[0]),
              "monte_carlo": float(np.polyfit(np.log(calls[2:]), np.log(c[2:]), 1)[0])}
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.loglog(calls, c, "o-", color=ORANGE, lw=2, ms=7, label=f"Classical Monte Carlo (slope {slopes['monte_carlo']:.2f})")
    ax.loglog(calls, q, "o-", color=BLUE, lw=2, ms=7, label=f"Quantum MLAE (slope {slopes['quantum']:.2f})")
    ax.set(title="Pricing error against model calls (200 repeats, no noise)", xlabel="Number of model calls",
           ylabel="RMS error in option price")
    ax.legend()
    save(fig, "06_convergence.png")
    return rows, slopes


def experiment_noise(problem, a_op, shots=200, repeats=40):
    """How gate noise damages the estimate, and what the noise-aware fit recovers."""
    powers = [0, 1, 2, 4, 8, 16]
    to_price, theta = problem.scale * DISCOUNT, np.arcsin(np.sqrt(problem.amplitude))
    rows, curves = [], {}
    for error in (0.0, 0.0003, 0.001, 0.003, 0.01):
        hits, built = estimators.measure_hits(a_op, powers, shots, estimators.make_backend(error),
                                              seed=31, repeats=repeats)
        curves[error] = hits.mean(axis=0) / shots
        plain = [estimators.mlae(powers, h, shots) for h in hits]
        fits = [estimators.noise_aware_mlae(powers, h, shots) for h in hits]
        rows.append({"cx_error": error, "rmse_plain": rmse(plain, problem.amplitude) * to_price,
                     "rmse_noise_aware": rmse([f[0] for f in fits], problem.amplitude) * to_price,
                     "median_fitted_decay": float(np.median([f[1] for f in fits]))})
    cx_counts = [int(c.count_ops().get("cx", 0)) for c in built]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(powers))
    axes[0].plot(x, np.sin((2 * np.array(powers) + 1) * theta) ** 2, "--", color=MUTED, lw=1.5, label="Theory")
    for error, colour in ((0.0, BLUE), (0.001, AQUA), (0.01, ORANGE)):
        axes[0].plot(x, curves[error], "o-", color=colour, lw=2, ms=7, label=f"CX error {error:.1%}")
    axes[0].set(title="Noise pulls the signal towards 1/2", xlabel="Grover power k", ylabel="P(payoff qubit = 1)",
                ylim=(0, 1.3))
    axes[0].set_xticks(x, powers)
    axes[0].legend(ncol=2, fontsize=9, loc="upper center")
    x = np.arange(len(rows))
    axes[1].semilogy(x, [r["rmse_plain"] for r in rows], "o-", color=ORANGE, lw=2, ms=7, label="Plain MLAE")
    axes[1].semilogy(x, [r["rmse_noise_aware"] for r in rows], "o-", color=BLUE, lw=2, ms=7, label="Noise-aware MLAE")
    axes[1].set(title="Pricing error under noise (40 repeats)", xlabel="CX gate error",
                ylabel="RMS error in option price (log scale)")
    axes[1].set_xticks(x, [f"{r['cx_error']:.2%}" for r in rows])
    axes[1].legend()
    fig.tight_layout()
    save(fig, "07_noise.png")
    return rows, {"powers": powers, "cx_counts": cx_counts}


def experiment_exposure(backend, maturity=2.0, shots=200):
    """Expected positive exposure of a forward at each quarter, then CVA."""
    delivery = MARKET.spot * exp(MARKET.rate * maturity)
    powers, rows = [0, 1, 2, 4, 8, 16], []
    for i, t in enumerate(np.arange(1, 9) * maturity / 8):
        strike = forward_exposure_strike(MARKET, delivery, maturity, t)
        problem = call_problem(MARKET, strike, t, N_QUBITS)
        hits, _ = estimators.measure_hits(circuits.a_operator(problem), powers, shots, backend, seed=41 + i)
        rows.append({"t": float(t), "epe_quantum": estimators.mlae(powers, hits[0], shots) * problem.scale,
                     "epe_discretised": problem.expectation,
                     "epe_exact": black_scholes_call(MARKET, strike, t) * exp(MARKET.rate * t)})
    times = np.array([r["t"] for r in rows])
    df = np.exp(-MARKET.rate * times)
    values = {k: cva(df * [r[f"epe_{k}"] for r in rows], times, hazard=0.02, recovery=0.40)
              for k in ("quantum", "discretised", "exact")}
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.plot(times, [r["epe_exact"] for r in rows], "-", color=MUTED, lw=2, label="Exact formula")
    ax.plot(times, [r["epe_quantum"] for r in rows], "o", color=BLUE, ms=9, label="Quantum estimate")
    ax.set(title="Expected positive exposure of a 2-year forward", xlabel="Years", ylabel="Exposure", ylim=(0, None))
    ax.legend(loc="lower right")
    save(fig, "08_exposure.png")
    return rows, values


def main():
    OUT.mkdir(exist_ok=True)
    backend = estimators.make_backend()
    problem = call_problem(MARKET, STRIKE, MATURITY, N_QUBITS)
    a_op = circuits.a_operator(problem)
    experiment_setup(problem, a_op)

    results = {
        "parameters": {"spot": MARKET.spot, "strike": STRIKE, "rate": MARKET.rate, "vol": MARKET.vol,
                       "maturity": MATURITY, "price_qubits": N_QUBITS},
        "benchmark": {"black_scholes": black_scholes_call(MARKET, STRIKE, MATURITY),
                      "discretised": problem.expectation * DISCOUNT, "amplitude": problem.amplitude,
                      "payoff_scale": problem.scale},
        "discretisation": [{"qubits": n, "price": call_problem(MARKET, STRIKE, MATURITY, n).expectation * DISCOUNT}
                           for n in range(2, 8)],
    }
    powers = [0, 1, 2, 4, 8, 16]
    hits, _ = estimators.measure_hits(a_op, powers, 200, backend, seed=5)
    results["single_mlae_run"] = {
        "powers": powers, "shots": 200, "hits": hits[0].tolist(), "calls": estimators.oracle_calls(powers, 200),
        "price": estimators.mlae(powers, hits[0], 200) * problem.scale * DISCOUNT}
    results["canonical"] = experiment_canonical(problem, a_op, backend)
    results["convergence"], results["convergence_slopes"] = experiment_convergence(problem, a_op, backend)
    results["noise"], results["noise_circuits"] = experiment_noise(problem, a_op)
    results["exposure"], results["cva"] = experiment_exposure(backend)
    (OUT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
