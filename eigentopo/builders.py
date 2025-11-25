# eigentopo/builders.py

from __future__ import annotations

from typing import List, Sequence, Tuple

from .pauli import PauliTerm
from .toric import ToricLattice


# ---------------------------------------------------------------------
# MaxCut term builder
# ---------------------------------------------------------------------


def build_maxcut_terms(
    vertices: Sequence[int],
    edges: Sequence[Tuple[int, int]],
    mixer_strength: float = 5.0,
) -> List[PauliTerm]:
    """
    Build PauliTerm list for a MaxCut-style Hamiltonian on a graph.

    We construct:
        H(s) = s * sum_{(i,j) in E} Z_i Z_j
             + mixer_strength * (1 - s) * sum_i X_i

    Parameters
    ----------
    vertices :
        Iterable of vertex labels; only the length is used here.
    edges :
        Iterable of (i, j) index pairs indicating the edges of the graph.
        Vertices are assumed to be 0..n-1 or at least indexable.
    mixer_strength :
        Overall factor for the X-mixer terms.

    Returns
    -------
    terms :
        List[PauliTerm] encoding the cost + mixer Hamiltonian.
    """
    v_list = list(vertices)
    n = len(v_list)
    terms: List[PauliTerm] = []

    # Cost: Z_i Z_j terms with coefficient gamma(s) ~ s
    for (i, j) in edges:
        # Build string like "ZIZZI" etc.
        pauli_chars = [
            "Z" if k in (i, j) else "I"
            for k in range(n)
        ]
        pauli_str = "".join(pauli_chars)

        # Use default arguments to avoid Python's late-binding lambda trap.
        terms.append(
            PauliTerm(
                pauli_string=pauli_str,
                coeff_fn=lambda s, i=i, j=j: float(s),
            )
        )

    # Mixer: X_i with coefficient beta(s) ~ mixer_strength * (1 - s)
    for i in range(n):
        pauli_chars = [
            "X" if k == i else "I"
            for k in range(n)
        ]
        pauli_str = "".join(pauli_chars)

        terms.append(
            PauliTerm(
                pauli_string=pauli_str,
                coeff_fn=lambda s, i=i: mixer_strength * float(1.0 - s),
            )
        )

    return terms


# ---------------------------------------------------------------------
# Toric code term builder
# ---------------------------------------------------------------------


def build_toric_terms(
    lattice: ToricLattice,
    J_e: float = 1.0,
    J_m: float = 1.0,
) -> List[PauliTerm]:
    """
    Build PauliTerm list for Kitaev's toric code on a given lattice.

    Hamiltonian structure (up to overall constants):

        H(s) = J_e (1 - s) * sum_v A_v  +  J_m s * sum_f B_f

    where:
      - A_v is a product of X on all edges incident to vertex v.
      - B_f is a product of Z on all edges around face f.

    Parameters
    ----------
    lattice :
        ToricLattice object describing vertices, edges, and faces.
        Edge index is treated as the qubit index.
    J_e :
        Coupling for star operators A_v.
    J_m :
        Coupling for plaquette operators B_f.

    Returns
    -------
    terms :
        List[PauliTerm] encoding the toric-code Hamiltonian.
    """
    n_edges = lattice.n_edges
    terms: List[PauliTerm] = []

    # ----------------- Star operators A_v (multi-X) -------------------

    # Build a mapping vertex -> list of edge indices touching that vertex.
    v_to_edges = {v: [] for v in lattice.vertices}
    for e_idx, (v1, v2) in enumerate(lattice.edges):
        v_to_edges[v1].append(e_idx)
        v_to_edges[v2].append(e_idx)

    # For each vertex, create a Pauli string with X on incident edges.
    for v, edge_list in v_to_edges.items():
        if not edge_list:
            continue

        pauli_chars = ["I"] * n_edges
        for e_idx in edge_list:
            pauli_chars[e_idx] = "X"
        pauli_str = "".join(pauli_chars)

        # Coefficient α(s) ~ J_e * (1 - s)
        terms.append(
            PauliTerm(
                pauli_string=pauli_str,
                coeff_fn=lambda s, v=v: J_e * float(1.0 - s),
            )
        )

    # ---------------- Plaquette operators B_f (multi-Z) ---------------

    for f_idx, face_edges in enumerate(lattice.faces):
        if not face_edges:
            continue

        pauli_chars = ["I"] * n_edges
        for e_idx in face_edges:
            pauli_chars[e_idx] = "Z"
        pauli_str = "".join(pauli_chars)

        # Coefficient β(s) ~ J_m * s
        terms.append(
            PauliTerm(
                pauli_string=pauli_str,
                coeff_fn=lambda s, f_idx=f_idx: J_m * float(s),
            )
        )

    return terms


# ---------------------------------------------------------------------
# MaxCut term builder Professor's style
# ---------------------------------------------------------------------


def build_maxcut_terms_prof_style(
    vertices: Sequence[int],
    edges: Sequence[Tuple[int, int]],
) -> List[PauliTerm]:
    """
    MaxCut Hamiltonian terms tuned to mimic professor's gate angles.

    We construct:

        H(s) = - s * sum_{(i,j) in E} Z_i Z_j
               + (5/2) * (1 - s) * sum_i X_i

    so that exp(-i H(s) Δt) has the same *per-term* exponent as:

        RX(5 * beta_k) with beta_k = (1-s)*Δt
        RZZ(-2 * gamma_k) with gamma_k = s*Δt

    where Δt is the step size T / n_steps.
    """
    v_list = list(vertices)
    n = len(v_list)
    terms: List[PauliTerm] = []

    # Cost terms: ZZ with coefficient c_ZZ(s) = -s
    for (i, j) in edges:
        pauli_chars = [
            "Z" if k in (i, j) else "I"
            for k in range(n)
        ]
        pauli_str = "".join(pauli_chars)

        # coeff = -s
        terms.append(
            PauliTerm(
                pauli_string=pauli_str,
                coeff_fn=lambda s, i=i, j=j: -float(s),
            )
        )

    # Mixer terms: X with coefficient c_X(s) = (5/2)*(1-s)
    for i in range(n):
        pauli_chars = [
            "X" if k == i else "I"
            for k in range(n)
        ]
        pauli_str = "".join(pauli_chars)

        terms.append(
            PauliTerm(
                pauli_string=pauli_str,
                coeff_fn=lambda s, i=i: 2.5 * float(1.0 - s),
            )
        )

    return terms