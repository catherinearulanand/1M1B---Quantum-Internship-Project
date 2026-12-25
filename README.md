# Quantum Amplitude Estimation for Option Pricing and Counterparty Exposure

**1M1B Quantum Computing Virtual Internship | Independent Project**

Banks price options and measure counterparty risk with Monte Carlo simulation, which converges slowly: to halve the error you need four times as many samples. This project builds quantum amplitude estimation (QAE) from basic gates in Qiskit, uses it to price a European call option and the exposure of a forward contract, and measures on a simulator whether the error really falls faster.

[Open the notebook in Google Colab](https://colab.research.google.com/github/catherinearulanand/1M1B---Quantum-Internship-Project/blob/main/notebooks/QAE_Option_Pricing.ipynb) | [Slides (PPTX)](docs/QAE_Option_Pricing.pptx) | [Slides (PDF)](docs/QAE_Option_Pricing.pdf)

## Main results

| Question | Result |
|---|---|
| Does the quantum price match? | One run gives **7.95**. The exact value on 3 price qubits is 7.99, and Black-Scholes gives 8.02. |
| Does the error fall faster? | Yes, without noise. Error scales as calls^**-1.03** for QAE and calls^**-0.51** for Monte Carlo. At 26,200 model calls the QAE error is 0.015 against 0.076. |
| Is quantum always better? | No. Below about 2,000 model calls plain Monte Carlo is about as good or better. |
| What does hardware-like noise do? | With a 1% CX error, plain QAE breaks down (price error 19.1). Fitting the noise as well brings it down to 0.88. |
| Does it extend to counterparty risk? | The exposure profile of a 2-year forward gives a CVA of **0.189** against the exact 0.190. |

![Convergence](results/06_convergence.png)

## How it works

1. **Load the prices.** The log-normal price at expiry is cut into 8 bins and stored in 3 qubits as `sum sqrt(p_i)|i>`, using a tree of RY rotations.
2. **Load the payoff.** One more qubit is rotated so that its probability of being 1 equals the scaled average payoff `a`. Price = `a` x scale x discount factor.
3. **Amplify.** The Grover operator `Q` rotates the state by `2*theta`, where `a = sin^2(theta)`. After `k` steps the probability of reading 1 is `sin^2((2k+1)*theta)`, which is far more sensitive to `theta`.
4. **Estimate.** Two methods are built and compared:
   - *Canonical QAE*: quantum phase estimation on `Q` with an inverse QFT.
   - *Maximum likelihood QAE (MLAE)*: run several values of `k`, then find the `theta` that best explains all counts. It needs no extra qubits and shorter circuits.
5. **Handle noise.** Noise pulls every probability towards 1/2. The noise-aware version fits the decay rate together with `theta`.
6. **Apply to exposure.** A forward's positive exposure `max(value, 0)` is itself a call payoff, so the same circuit gives the exposure at each date, and then the CVA.

| Circuit A (prices, then payoff) | Noise experiment |
|---|---|
| ![Circuit A](results/02_circuit_A.png) | ![Noise](results/07_noise.png) |

## Run it

Python 3.10 or newer.

```bash
git clone https://github.com/catherinearulanand/1M1B---Quantum-Internship-Project.git
cd 1M1B---Quantum-Internship-Project
pip install -r requirements.txt
python -m pytest            # 17 checks
python run_experiments.py   # rewrites results/ (figures and results.json)
```

## Repository layout

| Path | Contents |
|---|---|
| `qae_finance/market.py` | Price model, discretisation, Black-Scholes, exposure and CVA formulas |
| `qae_finance/circuits.py` | State loading, payoff, Grover operator, inverse QFT, phase estimation |
| `qae_finance/estimators.py` | Simulator runs, MLAE, noise-aware MLAE, canonical QAE, Monte Carlo |
| `run_experiments.py` | All experiments with fixed seeds |
| `tests/` | Checks against exact matrices and known formulas |
| `notebooks/` | Step-by-step walkthrough with outputs |
| `results/` | Figures and `results.json` |
| `docs/` | Project slides |

## Limitations

- **No real speed-up is claimed.** Everything runs on a classical simulator. The advantage shown is in the number of model calls, not in running time.
- **State loading does not scale as written.** The rotation tree needs a number of gates that grows exponentially with the qubits. Large problems need arithmetic circuits instead.
- **Three price qubits** cost 0.035 of accuracy against Black-Scholes. The table in `results.json` shows this falls below 0.000001 at 6 qubits.
- **The noise model is simple** (depolarising errors only), and the noise-aware fit assumes that form. Real devices also have readout and coherent errors.
- **A European call has an exact formula.** It was chosen so the answer can be checked. The method matters for products without one.
- All market data is made up (spot 100, volatility 20%, rate 5%). Nothing here is investment advice.

## References

- G. Brassard, P. Hoyer, M. Mosca, A. Tapp, *Quantum Amplitude Amplification and Estimation*, 2002. [arXiv:quant-ph/0005055](https://arxiv.org/abs/quant-ph/0005055)
- L. Grover, T. Rudolph, *Creating superpositions that correspond to efficiently integrable probability distributions*, 2002. [arXiv:quant-ph/0208112](https://arxiv.org/abs/quant-ph/0208112)
- Y. Suzuki et al., *Amplitude estimation without phase estimation*, 2020. [arXiv:1904.10246](https://arxiv.org/abs/1904.10246)
- N. Stamatopoulos et al., *Option Pricing using Quantum Computers*, Quantum 4, 291, 2020. [arXiv:1905.02666](https://arxiv.org/abs/1905.02666)
- [Qiskit](https://www.ibm.com/quantum/qiskit) and Qiskit Aer. The internship's Projects Handbook (Grover, phase estimation and noise projects) guided the choice of concepts.

## Use of AI tools

This project was developed with Claude, an AI assistant by Anthropic. Under the author's direction, Claude proposed the project, wrote the code, ran the simulations and drafted the documentation and slides. The methods come from the papers above; no code was copied from tutorials.
