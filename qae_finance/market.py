"""Classical finance side: the price model, its discretisation and the exact benchmarks.

The asset follows geometric Brownian motion, so S_t is log-normal. A quantum register of
n qubits can only hold 2**n prices, so the distribution is cut into 2**n bins. Each bin is
represented by its probability and by the *average* price inside it. Using bin averages
keeps the mean of S_t exact for every n.
"""
from dataclasses import dataclass
from math import erf, exp, log, sqrt

import numpy as np


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


@dataclass(frozen=True)
class Market:
    spot: float = 100.0
    rate: float = 0.05
    vol: float = 0.20


@dataclass(frozen=True)
class DiscreteProblem:
    """An expectation E[f(S)] written in the form the quantum circuit needs."""

    prices: np.ndarray   # representative price of each bin
    probs: np.ndarray    # probability of each bin, sums to 1
    payoff: np.ndarray   # f(price) for each bin
    scale: float         # max payoff; payoff / scale lies in [0, 1]

    @property
    def scaled_payoff(self) -> np.ndarray:
        return self.payoff / self.scale

    @property
    def amplitude(self) -> float:
        """The number a in [0, 1] that amplitude estimation has to find."""
        return float(self.probs @ self.scaled_payoff)

    @property
    def expectation(self) -> float:
        return self.amplitude * self.scale


def discretise(market: Market, t: float, n_qubits: int, width: float = 3.0):
    """Return (prices, probs) for S_t on 2**n_qubits bins.

    Bins are equally spaced in the standard normal variable z between -width and +width.
    The first and last bin also take the tails, so no probability is thrown away.
    """
    n_bins = 2**n_qubits
    edges = np.linspace(-width, width, n_bins + 1)
    edges[0], edges[-1] = -np.inf, np.inf
    sd = market.vol * sqrt(t)
    cdf = np.array([norm_cdf(z) for z in edges])
    probs = np.diff(cdf)
    # E[S ; z in bin] has a closed form: shift the normal by sd and multiply by the forward.
    shifted = np.array([norm_cdf(z - sd) for z in edges])
    prices = market.spot * exp(market.rate * t) * np.diff(shifted) / probs
    return prices, probs


def call_problem(market: Market, strike: float, t: float, n_qubits: int) -> DiscreteProblem:
    """Undiscounted call payoff max(S_t - strike, 0)."""
    prices, probs = discretise(market, t, n_qubits)
    payoff = np.maximum(prices - strike, 0.0)
    return DiscreteProblem(prices, probs, payoff, float(payoff.max()))


def black_scholes_call(market: Market, strike: float, t: float) -> float:
    """Exact call price, used as the benchmark."""
    sd = market.vol * sqrt(t)
    d1 = (log(market.spot / strike) + (market.rate + 0.5 * market.vol**2) * t) / sd
    return market.spot * norm_cdf(d1) - strike * exp(-market.rate * t) * norm_cdf(d1 - sd)


def forward_exposure_strike(market: Market, delivery: float, maturity: float, t: float) -> float:
    """A long forward is worth S_t - delivery*exp(-r(T-t)) at time t.

    Its positive exposure max(value, 0) is therefore a call payoff with this strike.
    """
    return delivery * exp(-market.rate * (maturity - t))


def cva(discounted_epe, times, hazard: float, recovery: float) -> float:
    """Credit valuation adjustment: loss given default x sum of EPE x default probability."""
    grid = np.concatenate([[0.0], np.asarray(times)])
    default_prob = np.exp(-hazard * grid[:-1]) - np.exp(-hazard * grid[1:])
    return float((1.0 - recovery) * np.dot(discounted_epe, default_prob))
