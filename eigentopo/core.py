# eigentopo/core.py

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from qiskit.quantum_info import SparsePauliOp
from .pauli import PauliTerm
from tqdm import tqdm


try:
    # SciPy is convenient for matrix exponentials
    from scipy.linalg import expm
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False
    # If SciPy is not available, you can later fall back
    # to Qiskit circuits + Operator(qc).data.


@dataclass
class EigenResult:
    """
    Container for eigenvalue/eigenvector data across a schedule s ∈ [0,1].

    Attributes
    ----------
    s_vals :
        Array of shape (n_steps,) with the sampled s-values.
    eigenvalues :
        List of arrays, each array of shape (2^n,) containing eigenvalues
        of U(s_k) or H(s_k), depending on the mode.
    eigenvectors :
        Optional list of arrays, each (2^n, 2^n) unitary whose columns
        are eigenvectors.
    """
    s_vals: np.ndarray
    eigenvalues: List[np.ndarray]
    eigenvectors: Optional[List[np.ndarray]] = None


class EigenProbe:
    """
    Main entry point for eigenvalue topology probing.

    Typical usage:

        from eigentopo import EigenProbe

        probe = EigenProbe.maxcut(vertices, edges, n_steps=50)
        result = probe.run()
        probe.plot_eigen_trajectories()
    """

    def __init__(
        self,
        n_qubits: int,
        terms: List[PauliTerm],
        n_steps: int = 50,
        T: float = 1.0,
        mode: str = "unitary",
        schedule: str = "linear",
        store_eigenvectors: bool = True,
    ) -> None:
        """
        Parameters
        ----------
        n_qubits :
            Number of qubits the Hamiltonian acts on.
        terms :
            List of PauliTerm objects defining H(s).
        n_steps :
            Number of sample points for s ∈ [0,1].
        T :
            Total "time" scale; in this MVP it's only used as an overall
            factor in the unitary exp(-i H(s) * T / n_steps) if desired.
        mode :
            "unitary"  -> diagonalize U(s) = exp(-i H(s) Δt)
            "hermitian" -> diagonalize H(s) directly.
        schedule :
            Currently only "linear" is supported; defines how s_k values
            are spaced between 0 and 1.
        store_eigenvectors :
            Whether to store eigenvectors as well as eigenvalues.
        """
        self.n_qubits = int(n_qubits)
        self.terms = list(terms)
        self.n_steps = int(n_steps)
        self.T = float(T)
        self.mode = mode
        self.schedule = schedule
        self.store_eigenvectors = store_eigenvectors

        self._result: Optional[EigenResult] = None

    # ------------------------------------------------------------------
    # Classmethod constructors (high-level entry points)
    # ------------------------------------------------------------------

    @classmethod
    def custom_pauli(
        cls,
        n_qubits: int,
        terms: List[PauliTerm],
        n_steps: int = 50,
        T: float = 1.0,
        mode: str = "unitary",
        schedule: str = "linear",
        store_eigenvectors: bool = True,
    ) -> "EigenProbe":
        """
        Generic constructor from a list of PauliTerm objects.

        This is the underlying engine used by all specialized helpers
        like .maxcut() and .toric().
        """
        return cls(
            n_qubits=n_qubits,
            terms=terms,
            n_steps=n_steps,
            T=T,
            mode=mode,
            schedule=schedule,
            store_eigenvectors=store_eigenvectors,
        )

    @classmethod
    def maxcut(
        cls,
        vertices,
        edges,
        n_steps: int = 50,
        T: float = 1.0,
        mixer_strength: float = 5.0,
        schedule: str = "linear",
        store_eigenvectors: bool = True,
    ) -> "EigenProbe":
        """
        Convenience constructor for MaxCut on a given graph.

        Turns the graph (vertices, edges) into:
          - ZZ cost terms with coefficient ~ s
          - X mixer terms with coefficient ~ mixer_strength * (1 - s)
        and delegates to .custom_pauli().
        """
        from .builders import build_maxcut_terms  # implemented in builders.py later

        terms = build_maxcut_terms(vertices, edges, mixer_strength=mixer_strength)
        return cls(
            n_qubits=len(vertices),
            terms=terms,
            n_steps=n_steps,
            T=T,
            mode="unitary",
            schedule=schedule,
            store_eigenvectors=store_eigenvectors,
        )

    @classmethod
    def toric(
        cls,
        lattice,
        n_steps: int = 50,
        T: float = 1.0,
        J_e: float = 1.0,
        J_m: float = 1.0,
        schedule: str = "linear",
        store_eigenvectors: bool = True,
    ) -> "EigenProbe":
        """
        Convenience constructor for Kitaev's toric code on a given lattice.

        The lattice (ToricLattice) describes vertices, edges, and faces.
        This builds:
          - star operators A_v (multi-X terms) with coefficient ~ J_e (1 - s)
          - plaquette operators B_f (multi-Z terms) with coefficient ~ J_m s
        and delegates to .custom_pauli().
        """
        from .builders import build_toric_terms  # implemented in builders.py later

        terms = build_toric_terms(lattice, J_e=J_e, J_m=J_m)
        return cls(
            n_qubits=lattice.n_edges,
            terms=terms,
            n_steps=n_steps,
            T=T,
            mode="unitary",
            schedule=schedule,
            store_eigenvectors=store_eigenvectors,
        )

    @classmethod
    def maxcut_prof_style(
        cls,
        vertices,
        edges,
        n_steps: int = 50,
        T: float = 1.0,
        schedule: str = "linear",
        store_eigenvectors: bool = True,
    ) -> "EigenProbe":
        """
        MaxCut probe with coefficients tuned to mimic the professor's
        RX/RZZ angle conventions as closely as possible within a
        single-exponential model.
        """
        from .builders import build_maxcut_terms_prof_style

        terms = build_maxcut_terms_prof_style(vertices, edges)
        return cls(
            n_qubits=len(vertices),
            terms=terms,
            n_steps=n_steps,
            T=T,
            mode="unitary",
            schedule=schedule,
            store_eigenvectors=store_eigenvectors,
        )


    # ------------------------------------------------------------------
    # Core internals
    # ------------------------------------------------------------------

    def _build_s_values(self) -> np.ndarray:
        """
        Build the array of s-values in [0, 1].

        In the MVP we only support a simple linear schedule.
        """
        if self.schedule != "linear":
            raise NotImplementedError(
                f"Schedule '{self.schedule}' not implemented in MVP "
                "(only 'linear' is supported)."
            )
        return np.linspace(0.0, 1.0, self.n_steps)

    def _build_sparse_hamiltonian(self, s: float) -> SparsePauliOp:
        """
        Build the SparsePauliOp representation of

            H(s) = sum_j c_j(s) P_j

        from the stored PauliTerm objects.
        """
        labels = []
        coeffs = []

        for term in self.terms:
            c = term.coeff(s)
            # skip exact zeros to keep things cleaner
            if c == 0.0:
                continue
            labels.append(term.pauli_string)
            coeffs.append(c)

        if not labels:
            # if everything is zero, return a zero operator
            return SparsePauliOp.from_list(
                [("I" * self.n_qubits, 0.0)]
            )

        return SparsePauliOp(labels, coeffs)

    def _build_hamiltonian_matrix(self, s: float) -> np.ndarray:
        """
        Return the dense matrix H(s) as a NumPy array of shape (2^n, 2^n).
        """
        H_sparse = self._build_sparse_hamiltonian(s)
        H_dense = H_sparse.to_matrix()
        return np.asarray(H_dense, dtype=complex)

    def _build_unitary_matrix(self, s: float) -> np.ndarray:
        """
        Return the dense matrix U(s) corresponding to exp(-i H(s) Δt).

        MVP choice:
          - Δt = T / n_steps
          - Use SciPy expm if available.
        """
        if not _HAS_SCIPY:
            raise RuntimeError(
                "SciPy is required for matrix exponentials in this MVP. "
                "Install scipy or implement a circuit-based fallback."
            )

        H = self._build_hamiltonian_matrix(s)
        dt = self.T / self.n_steps if self.n_steps > 0 else 1.0
        U = expm(-1j * H * dt)
        return U

    # in eigentopo/core.py
        
    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> EigenResult:
        """
        Run the eigen probe with a tqdm progress bar:

        - sample s-values in [0,1],
        - build H(s) or U(s),
        - diagonalize,
        - store eigenvalues (and eigenvectors if requested).

        Returns an EigenResult object.
        """
        s_vals = self._build_s_values()
        eigenvalues: List[np.ndarray] = []
        eigenvectors: List[np.ndarray] = []

        # tqdm loop
        for idx, s in enumerate(tqdm(s_vals, desc="Eigen probe", ncols=80)):
            if self.mode == "hermitian":
                H = self._build_hamiltonian_matrix(s)
                vals, vecs = np.linalg.eigh(H)
            elif self.mode == "unitary":
                U = self._build_unitary_matrix(s)
                vals, vecs = np.linalg.eig(U)
            else:
                raise ValueError(f"Unknown mode '{self.mode}'.")

            eigenvalues.append(vals)
            if self.store_eigenvectors:
                eigenvectors.append(vecs)

        result = EigenResult(
            s_vals=s_vals,
            eigenvalues=eigenvalues,
            eigenvectors=eigenvectors if self.store_eigenvectors else None,
        )

        self._result = result
        return result

    def plot_eigen_trajectories(self, radial_separation: bool = True, radial_scale: float = 1.0,) -> None:
            """
            Convenience wrapper that forwards to eigentopo.plotting.plot_eigen_trajectories.
            """
            if self._result is None:
                raise RuntimeError("No result stored. Call run() before plotting.")

            from .plotting import plot_eigen_trajectories  # defined in plotting.py later

            plot_eigen_trajectories(self._result, radial_separation=radial_separation,  radial_scale=radial_scale)
