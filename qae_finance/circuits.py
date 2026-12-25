"""Quantum circuits, built from basic Qiskit gates.

Register layout: qubits 0..n-1 hold the price index (qubit 0 is the least significant bit)
and qubit n is the "payoff" qubit. The amplitude we want is P(payoff qubit = 1).
"""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import UCRYGate

from .market import DiscreteProblem


def load_distribution(probs: np.ndarray) -> QuantumCircuit:
    """Prepare sum_i sqrt(p_i)|i> with a tree of controlled RY rotations (Grover-Rudolph).

    The most significant qubit splits the probability into a lower and an upper half.
    Every later qubit splits each part again, controlled on the qubits already set.
    """
    n = int(np.log2(len(probs)))
    qc = QuantumCircuit(n, name="P(price)")
    for level in range(n):
        target = n - 1 - level
        blocks = np.asarray(probs).reshape(2**level, 2, -1).sum(axis=2)
        angles = 2 * np.arctan2(np.sqrt(blocks[:, 1]), np.sqrt(blocks[:, 0]))
        if level == 0:
            qc.ry(angles[0], target)
        else:
            controls = list(range(target + 1, n))
            qc.append(UCRYGate([float(a) for a in angles]), [target] + controls)
    return qc


def load_payoff(scaled_payoff: np.ndarray) -> QuantumCircuit:
    """Rotate the payoff qubit so that P(1 | price i) = f_i, with f_i in [0, 1]."""
    n = int(np.log2(len(scaled_payoff)))
    qc = QuantumCircuit(n + 1, name="F(payoff)")
    angles = 2 * np.arcsin(np.sqrt(np.clip(scaled_payoff, 0.0, 1.0)))
    qc.append(UCRYGate([float(a) for a in angles]), [n] + list(range(n)))
    return qc


def a_operator(problem: DiscreteProblem) -> QuantumCircuit:
    """A|0> = sqrt(1-a)|bad>|0> + sqrt(a)|good>|1>, where a = E[payoff] / scale."""
    n = int(np.log2(len(problem.probs)))
    qc = QuantumCircuit(n + 1, name="A")
    qc.compose(load_distribution(problem.probs), range(n), inplace=True)
    qc.compose(load_payoff(problem.scaled_payoff), range(n + 1), inplace=True)
    return qc


def grover_operator(a_op: QuantumCircuit, controlled: bool = False) -> QuantumCircuit:
    """Q = A (2|0><0| - I) A^dagger (I - 2|good><good|), a rotation by 2*theta.

    For the controlled version only the two reflections need a control: when the control
    is 0 they vanish and A A^dagger cancels to the identity. The control is the last qubit.
    """
    size = a_op.num_qubits
    qc = QuantumCircuit(size + int(controlled), name="cQ" if controlled else "Q")
    work = list(range(size))
    ctrl = [size] if controlled else []

    # Reflection 1: flip the sign of states whose payoff qubit is 1.
    if controlled:
        qc.cz(size, size - 1)
    else:
        qc.z(size - 1)
    qc.compose(a_op.inverse(), work, inplace=True)
    # Reflection 2: X..X (multi-controlled Z) X..X flips the sign of |0...0>.
    qc.x(work)
    qc.h(size - 1)
    qc.mcx(work[:-1] + ctrl, size - 1)
    qc.h(size - 1)
    qc.x(work)
    qc.compose(a_op, work, inplace=True)
    # The step above gives I - 2|0><0|. The missing factor -1 matters once Q is controlled.
    if controlled:
        qc.z(size)
    else:
        qc.global_phase += np.pi
    return qc


def amplified_circuit(a_op: QuantumCircuit, power: int) -> QuantumCircuit:
    """Q^power A|0>, then measure the payoff qubit. P(1) = sin^2((2*power + 1)*theta)."""
    qc = QuantumCircuit(a_op.num_qubits, 1)
    qc.compose(a_op, inplace=True)
    q_op = grover_operator(a_op)
    for _ in range(power):
        qc.compose(q_op, inplace=True)
    qc.measure(a_op.num_qubits - 1, 0)
    return qc


def inverse_qft(m: int) -> QuantumCircuit:
    """Inverse quantum Fourier transform on m qubits."""
    qft = QuantumCircuit(m)
    for j in reversed(range(m)):
        qft.h(j)
        for k in reversed(range(j)):
            qft.cp(np.pi / 2 ** (j - k), k, j)
    for j in range(m // 2):
        qft.swap(j, m - 1 - j)
    inv = qft.inverse()
    inv.name = "IQFT"
    return inv


def qpe_circuit(a_op: QuantumCircuit, m: int) -> QuantumCircuit:
    """Canonical amplitude estimation: phase estimation on Q with m evaluation qubits."""
    size = a_op.num_qubits
    qc = QuantumCircuit(size + m, m)
    qc.compose(a_op, range(size), inplace=True)
    qc.h(range(size, size + m))
    cq = grover_operator(a_op, controlled=True)
    for j in range(m):
        for _ in range(2**j):
            qc.compose(cq, list(range(size)) + [size + j], inplace=True)
    qc.compose(inverse_qft(m), range(size, size + m), inplace=True)
    qc.measure(range(size, size + m), range(m))
    return qc
