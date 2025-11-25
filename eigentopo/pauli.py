# eigentopo/pauli.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


CoeffFn = Callable[[float], float]


@dataclass
class PauliTerm:
    """
    Represents a single Pauli term in a Hamiltonian:

        H(s) = sum_j c_j(s) P_j

    where P_j is a tensor product of single-qubit Paulis encoded
    as a string like "ZIXYI", and c_j(s) is a real coefficient
    that can depend on a scalar parameter s ∈ [0, 1].

    Attributes
    ----------
    pauli_string :
        String of length n_qubits over the alphabet {I, X, Y, Z}.
    coeff_fn :
        Function c(s) returning a real coefficient for given s.
    """
    pauli_string: str
    coeff_fn: CoeffFn

    def coeff(self, s: float) -> float:
        """Return the coefficient c(s)."""
        return float(self.coeff_fn(s))

    @property
    def n_qubits(self) -> int:
        """Number of qubits this term acts on."""
        return len(self.pauli_string)

    def __repr__(self) -> str:
        return f"PauliTerm(pauli='{self.pauli_string}', coeff_fn={self.coeff_fn})"
