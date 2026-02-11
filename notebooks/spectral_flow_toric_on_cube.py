"""
Spectral Flow: Toric Code on a Cube (12 edges) with Driver Interpolation

- All experiment knobs are in CONFIG
- Deterministic via SEED
- Clean Hamiltonian-apply functions
- Robust subspace/Ritz eigensolver (no list-matrix fragility)
- Optional "continuation" in s (reuse subspace from previous s)
- Duplicate-face detection (warns you loudly)
- Outputs: eigenvalue curves + gap curve (optional)

Run:
    python spflow_toric_cube_meeting.py
"""

from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt


# -----------------------------
# CONFIG (change these for experiments)
# -----------------------------
CONFIG = dict(
    # Model
    N_EDGES=12,

    # Interpolation
    N_STEPS=51,           # number of s points in [0,1]
    S_MIN=0.0,
    S_MAX=1.0,

    # Eigensolver (Ritz/subspace iteration)
    N_EIG=4,              # how many lowest eigenvalues to track
    SUBSPACE_DIM=8,       # dimension of working subspace (>= N_EIG, typically 2*N_EIG or 3*N_EIG)
    OUTER_ITERS=30,       # subspace iteration loops per s
    POWER_STEPS=1,        # how many times to apply H before re-orthonormalizing per outer iter

    # Numerical
    ORTHO_EPS=1e-12,

    # Experiment controls
    SEED=0,
    CONTINUATION=True,    # reuse subspace from previous s for smoother tracking

    # Debug/verbosity
    VERBOSE=False,
    PRINT_EVERY=10,

    # Plot controls
    PLOT_GAP=True,        # also plot gap E1-E0
)


# -----------------------------
# Toric code geometry (cube)
# -----------------------------
# Each list item is a set of edge-qubit indices participating in the stabilizer term.
stars = [
    [0, 1, 2],
    [0, 3, 4],
    [1, 3, 5],
    [2, 4, 5],
    [6, 7, 8],
    [6, 9, 10],
    [7, 9, 11],
    [8, 10, 11],
]

faces = [
    [0, 1, 3, 5],
    [0, 2, 4, 5],
    [0, 6, 9, 10],
    [0, 6, 7, 8],
    [1, 3, 6, 9],
    [1, 5, 7, 9],
    [2, 4, 6, 10],
    [2, 5, 8, 10],
    [3, 4, 6, 11],
    [3, 5, 7, 11],
    [4, 5, 8, 11],
    [1, 5, 7, 9],  # NOTE: this was duplicated in your original. We'll warn if duplicates exist.
]


def warn_if_duplicates(term_list: list[list[int]], name: str) -> None:
    canonical = [tuple(sorted(t)) for t in term_list]
    seen = {}
    dups = []
    for idx, t in enumerate(canonical):
        if t in seen:
            dups.append((seen[t], idx, t))
        else:
            seen[t] = idx
    if dups:
        print(f"\n[WARNING] Duplicate terms detected in {name}:")
        for a, b, t in dups:
            print(f"  - term #{a} and term #{b} are both {list(t)}")
        print("This will double-count that stabilizer term unless you remove one.\n")


# -----------------------------
# Fast bit utilities
# -----------------------------
def popcount_u64(x: int) -> int:
    # Works fine for <= 64-bit integers; we only use 12 bits anyway.
    return int(x).bit_count()


# -----------------------------
# Hamiltonian pieces
# -----------------------------
def apply_driver_R(w: np.ndarray, n_edges: int) -> np.ndarray:
    """
    Driver Hamiltonian H_R: sum_i X_i  (same as your hr_on_state)
    Acts by flipping each bit i in the basis index.
    """
    dm = 1 << n_edges
    idx = np.arange(dm, dtype=np.int64)

    out = np.zeros_like(w)
    for i in range(n_edges):
        out += w[idx ^ (1 << i)]
    return out


def apply_toric(w: np.ndarray, stars_: list[list[int]], faces_: list[list[int]]) -> np.ndarray:
    """
    Toric-code stabilizer Hamiltonian (unnormalized):
      H_TC = sum_star A_s + sum_face B_p
    where A_s is product of X on star edges,
          B_p is product of Z on face edges.

    NOTE: signs here match your original code's structure.
    """
    dm = w.shape[0]
    n_edges = int(np.log2(dm))
    idx = np.arange(dm, dtype=np.int64)

    out = np.zeros_like(w)

    # Star terms (X-cluster flips)
    for term in stars_:
        mask = 0
        for q in term:
            mask |= (1 << q)
        out += w[idx ^ mask]

    # Face terms (Z-cluster phases)
    for term in faces_:
        mask = 0
        for q in term:
            mask |= (1 << q)
        # phase = (-1)^(popcount(idx & mask))
        # vectorized popcount via bit_count on python ints is not vectorized,
        # so we do a small loop over dm=4096 (fine).
        phase = np.empty(dm, dtype=w.dtype)
        for k in range(dm):
            phase[k] = -1.0 if (popcount_u64(int(idx[k] & mask)) & 1) else 1.0
        out += phase * w

    return out


def apply_H(s: float, w: np.ndarray, n_edges: int) -> np.ndarray:
    """
    Interpolating Hamiltonian:
      H(s) = (1-s) * H_R + s * H_TC
    """
    return (1.0 - s) * apply_driver_R(w, n_edges) + s * apply_toric(w, stars, faces)


# -----------------------------
# Linear algebra helpers
# -----------------------------
def orthonormalize_columns(Q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Modified Gram-Schmidt on columns.
    Returns Q with orthonormal columns; may drop near-zero columns.
    """
    m, k = Q.shape
    cols = []
    for j in range(k):
        v = Q[:, j].copy()
        for u in cols:
            v -= np.dot(u.conj(), v) * u
        nrm = np.linalg.norm(v)
        if nrm > eps:
            cols.append(v / nrm)
    if not cols:
        raise RuntimeError("Orthonormalization failed: all vectors were near-zero.")
    return np.stack(cols, axis=1)  # (m, k_eff)


def ritz_lowest_eigs(s: float, Q: np.ndarray, n_edges: int, n_eig: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Rayleigh-Ritz on subspace spanned by columns of Q.

    Returns:
      evals (n_eig,), evecs_full (dm, n_eig), HQ (dm, k)
    """
    # HQ: apply H to each basis vector in subspace
    k = Q.shape[1]
    dm = Q.shape[0]
    HQ = np.zeros((dm, k), dtype=Q.dtype)
    for j in range(k):
        HQ[:, j] = apply_H(s, Q[:, j], n_edges)

    # Projected matrix: Mat = Q^T * H * Q = Q^T * HQ
    Mat = Q.conj().T @ HQ  # (k, k) symmetric-ish
    evals, evecs = np.linalg.eigh(Mat)  # sorted ascending
    evals = evals[:n_eig]
    evecs = evecs[:, :n_eig]           # (k, n_eig)

    # Lift back to full space
    evecs_full = Q @ evecs             # (dm, n_eig)
    # Normalize lifted vectors (important)
    for i in range(evecs_full.shape[1]):
        nrm = np.linalg.norm(evecs_full[:, i])
        if nrm > 0:
            evecs_full[:, i] /= nrm

    return evals, evecs_full, HQ


def subspace_iteration_for_s(
    s: float,
    Q_init: np.ndarray,
    n_edges: int,
    n_eig: int,
    subspace_dim: int,
    outer_iters: int,
    power_steps: int,
    eps: float,
    verbose: bool,
    print_every: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Iteratively improves a subspace Q to approximate the lowest n_eig eigenpairs.
    Returns (evals, Q_final) where Q_final is an orthonormal basis (dm, k).
    """
    Q = orthonormalize_columns(Q_init, eps=eps)

    # Ensure we have enough columns
    dm = Q.shape[0]
    if Q.shape[1] < subspace_dim:
        extra = np.random.randn(dm, subspace_dim - Q.shape[1])
        Q = np.concatenate([Q, extra], axis=1)
        Q = orthonormalize_columns(Q, eps=eps)

    # Iterate
    evals = None
    for it in range(outer_iters):
        # Ritz step
        evals, evecs_full, _HQ = ritz_lowest_eigs(s, Q, n_edges, n_eig=n_eig)

        # Build new subspace:
        # Start with the current best approximate eigenvectors
        Q_new = evecs_full

        # Add "power iterations" to enrich subspace (optional)
        # This helps stabilize / improve convergence.
        V = evecs_full.copy()
        for _ in range(power_steps):
            for j in range(V.shape[1]):
                V[:, j] = apply_H(s, V[:, j], n_edges)
            Q_new = np.concatenate([Q_new, V], axis=1)

        # If still too small, pad random
        if Q_new.shape[1] < subspace_dim:
            extra = np.random.randn(dm, subspace_dim - Q_new.shape[1])
            Q_new = np.concatenate([Q_new, extra], axis=1)

        # Orthonormalize and truncate to subspace_dim
        Q = orthonormalize_columns(Q_new, eps=eps)
        if Q.shape[1] > subspace_dim:
            Q = Q[:, :subspace_dim]

        if verbose and ((it + 1) % print_every == 0 or it == 0):
            gap = float(evals[1] - evals[0]) if len(evals) >= 2 else float("nan")
            print(f"s={s:.3f}  iter={it+1:02d}  evals={np.round(evals, 6)}  gap={gap:.6f}  k={Q.shape[1]}")

    return evals, Q


# -----------------------------
# Main run
# -----------------------------
def main():
    np.random.seed(int(CONFIG["SEED"]))

    warn_if_duplicates(faces, "faces")

    n_edges = int(CONFIG["N_EDGES"])
    dm = 1 << n_edges

    n_steps = int(CONFIG["N_STEPS"])
    s_vals = np.linspace(float(CONFIG["S_MIN"]), float(CONFIG["S_MAX"]), n_steps)

    n_eig = int(CONFIG["N_EIG"])
    k = int(CONFIG["SUBSPACE_DIM"])
    assert k >= n_eig, "SUBSPACE_DIM must be >= N_EIG."

    # Storage
    eigvals = np.zeros((n_steps, n_eig), dtype=float)

    # Initial subspace
    Q = np.random.randn(dm, k)

    for i, s in enumerate(s_vals):
        if not CONFIG["CONTINUATION"] and i > 0:
            Q = np.random.randn(dm, k)

        evals, Q = subspace_iteration_for_s(
            s=float(s),
            Q_init=Q,
            n_edges=n_edges,
            n_eig=n_eig,
            subspace_dim=k,
            outer_iters=int(CONFIG["OUTER_ITERS"]),
            power_steps=int(CONFIG["POWER_STEPS"]),
            eps=float(CONFIG["ORTHO_EPS"]),
            verbose=bool(CONFIG["VERBOSE"]),
            print_every=int(CONFIG["PRINT_EVERY"]),
        )

        eigvals[i, :] = evals

    # -----------------------------
    # Plot: eigenvalues vs s
    # -----------------------------
    plt.figure()
    for j in range(n_eig):
        plt.scatter(s_vals, eigvals[:, j], s=30)  # don't set colors; matplotlib defaults
    plt.xlabel("s")
    plt.ylabel("Eigenvalues (lowest)")
    plt.title("Spectral Flow: H(s) = (1-s)H_R + s H_TC")
    plt.tight_layout()
    plt.show()

    # Optional: gap
    if CONFIG["PLOT_GAP"] and n_eig >= 2:
        gap = eigvals[:, 1] - eigvals[:, 0]
        plt.figure()
        plt.scatter(s_vals, gap, s=30)
        plt.xlabel("s")
        plt.ylabel("Gap: E1 - E0")
        plt.title("Spectral Gap Along the Path")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
