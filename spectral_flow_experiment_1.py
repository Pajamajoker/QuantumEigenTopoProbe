#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
MaxCut Digitized-QAA Experiment Harness (Histogram + Spectral Flow)

What it does:
1) Builds a digitized QAA/QAOA-style circuit with schedule:
      s_k = linspace(0,1,K)
      beta_k  = (1-s_k)*dt
      gamma_k = s_k*dt
   Mixer: RX(mixer_scale * beta_k) on each qubit
   Cost : RZZ(-2 * gamma_k) on each edge

2) Runs measurements (AerSimulator) -> histogram + top bitstrings + cut values

3) Optionally computes spectral flow for cumulative evolution U(0->s_k):
      U_total(k) = U_step(k) ... U_step(1)
   then eigenphases theta_j(s_k) = arg(eigvals(U_total(k)))
   and the crowding diagnostic: min adjacent phase spacing vs s

Notes:
- Spectral flow uses dense 2^n matrices (Operator). For n=10 and K~160-240, OK.
- For very large K (like 500) + spectral flow, it can be slow.
"""

import argparse
import itertools
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt

from qiskit import QuantumCircuit
from qiskit_aer import Aer
from qiskit.quantum_info import Operator
from qiskit.visualization import plot_histogram


Edge = Tuple[int, int]

# -----------------------------
# Graph registry (easy switching)
# -----------------------------
GRAPHS: Dict[str, List[Edge]] = {
    "latest10": [
        (0, 1),(0, 2),(0, 3),(0, 4),
        (1, 2),(1, 3),(1, 4),(1, 5),(1, 6),(1, 7),
        (2, 4),(2, 5),(2, 6),(2, 9),
        (3, 4),(3, 5),(3, 6),
        (4, 5),
        (5, 7),
        (6, 7),(6, 8),(6, 9),
        (7, 8),(7, 9),
        (8, 9),
    ],
    "latest7": [
        (0,1),(0,2),(2,5),(5,6),(6,4),(4,3),(3,1),(3,6),
    ],
}


# -----------------------------
# Basic helpers
# -----------------------------
def infer_n(E: List[Edge]) -> int:
    return max(max(u, v) for (u, v) in E) + 1 if E else 0


def reverse_qiskit_str(s: str) -> str:
    """Qiskit returns z_{n-1}...z_0, convert to z0..z_{n-1}."""
    return s[::-1]


def cut_value(z_lsb0: str, E: List[Edge]) -> int:
    """z_lsb0 is 'z0 z1 ... z_{n-1}'."""
    z = [int(c) for c in z_lsb0]
    return sum(1 for (u, v) in E if z[u] != z[v])


@dataclass
class BruteForceResult:
    best_cut: int
    degeneracy: int
    best_solutions_lsb0: List[str]


def brute_force(E: List[Edge], n: int, max_n: int = 16) -> Optional[BruteForceResult]:
    if n > max_n:
        return None
    best = -1
    sols: List[str] = []
    for z in itertools.product([0, 1], repeat=n):
        s = "".join(map(str, z))  # z0..z_{n-1}
        c = cut_value(s, E)
        if c > best:
            best = c
            sols = [s]
        elif c == best:
            sols.append(s)
    return BruteForceResult(best_cut=best, degeneracy=len(sols), best_solutions_lsb0=sols)


# -----------------------------
# Build digitized QAA circuit (MATCHED STYLE)
# -----------------------------
def build_digitized_qaa(
    E: List[Edge],
    n: int,
    K: int,
    T: float,
    mixer_scale: float = 5.0,   # matches your earlier rx(5*bk)
    prepare_plus: bool = True,
) -> QuantumCircuit:
    dt = T / K
    s_vals = np.linspace(0.0, 1.0, K, endpoint=True)
    beta = (1.0 - s_vals) * dt
    gamma = s_vals * dt

    qc = QuantumCircuit(n, n)
    if prepare_plus:
        qc.h(range(n))

    for k in range(K):
        bk = float(beta[k])
        gk = float(gamma[k])

        # Mixer
        for q in range(n):
            qc.rx(mixer_scale * bk, q)

        # Cost
        for (i, j) in E:
            qc.rzz(-2.0 * gk, i, j)

    return qc


# -----------------------------
# Histogram
# -----------------------------
def run_histogram(qc: QuantumCircuit, shots: int) -> Dict[str, int]:
    qcm = qc.copy()
    qcm.measure(range(qc.num_qubits), range(qc.num_qubits))
    backend = Aer.get_backend("aer_simulator")
    result = backend.run(qcm, shots=shots).result()
    return result.get_counts()


def save_topN_hist(counts: Dict[str, int], outdir: str, tag: str, topN: int = 20) -> str:
    os.makedirs(outdir, exist_ok=True)
    top = dict(sorted(counts.items(), key=lambda x: x[1], reverse=True)[:topN])
    fig = plt.figure(figsize=(14, 5))
    plot_histogram(top, title=f"Top-{topN} measurement outcomes ({tag})")
    plt.tight_layout()
    path = os.path.join(outdir, f"hist_top{topN}_{tag}.png")
    plt.savefig(path, dpi=220)
    plt.close(fig)
    return path


# -----------------------------
# Spectral flow (cumulative U)
# -----------------------------
def wrap_to_pi(x: np.ndarray) -> np.ndarray:
    return (x + np.pi) % (2 * np.pi) - np.pi


def min_adjacent_phase_spacing(phases: np.ndarray) -> float:
    """
    phases: array of phases in radians (any range).
    Return minimum adjacent spacing on the circle.
    """
    ph = np.sort(wrap_to_pi(phases))
    diffs = np.roll(ph, -1) - ph
    diffs = (diffs + 2 * np.pi) % (2 * np.pi)
    return float(np.min(diffs))


@dataclass
class SpectralFlowResult:
    s: np.ndarray            # (K,)
    phases: np.ndarray       # (K, keep)
    min_spacing: np.ndarray  # (K,)


def compute_spectral_flow(
    E: List[Edge],
    n: int,
    K: int,
    T: float,
    mixer_scale: float = 5.0,
    keep: int = 16,
    unwrap: bool = True,
    verbose: bool = True,
) -> SpectralFlowResult:
    """
    Compute eigenphases of cumulative U(0->s_k) for k=1..K.
    Uses dense matrices; feasible up to ~12 qubits on a laptop (depends).
    """
    dim = 2 ** n
    keep = int(max(1, min(keep, dim)))

    dt = T / K
    s_vals = np.linspace(0.0, 1.0, K, endpoint=True)
    beta = (1.0 - s_vals) * dt
    gamma = s_vals * dt

    U_total = np.eye(dim, dtype=complex)

    phases_kept = []
    min_spacings = []

    for k in range(K):
        bk = float(beta[k])
        gk = float(gamma[k])

        # one-step unitary at this s
        qc_step = QuantumCircuit(n)
        for q in range(n):
            qc_step.rx(mixer_scale * bk, q)
        for (i, j) in E:
            qc_step.rzz(-2.0 * gk, i, j)

        U_step = Operator(qc_step).data
        U_total = U_step @ U_total

        eigvals = np.linalg.eigvals(U_total)
        phases = np.angle(eigvals)  # (-pi, pi]

        # Keep a consistent subset for plotting: sort by phase and take first keep
        idx = np.argsort(phases)
        ph_kept = phases[idx][:keep]
        phases_kept.append(ph_kept)

        min_spacings.append(min_adjacent_phase_spacing(phases[idx][:keep]))

        if verbose and ((k + 1) % max(1, K // 10) == 0):
            print(f"[spectral] step {k+1}/{K}  s={s_vals[k]:.3f}")

    phases_kept = np.array(phases_kept)      # (K, keep)
    min_spacings = np.array(min_spacings)    # (K,)

    phases_plot = np.unwrap(phases_kept, axis=0) if unwrap else phases_kept

    return SpectralFlowResult(s=s_vals, phases=phases_plot, min_spacing=min_spacings)


def save_spectral_plots(flow: SpectralFlowResult, outdir: str, tag: str) -> Tuple[str, str]:
    os.makedirs(outdir, exist_ok=True)

    # Bands
    fig = plt.figure(figsize=(10, 5))
    for j in range(flow.phases.shape[1]):
        plt.plot(flow.s, flow.phases[:, j], linewidth=1.1)
    plt.xlabel("Interpolation parameter  s")
    plt.ylabel("Eigenphase  θ(s)  [radians]")
    plt.title(f"Spectral flow of eigenphases for cumulative evolution U(0→s) ({tag})")
    plt.grid(True, alpha=0.35)
    plt.tight_layout()
    p1 = os.path.join(outdir, f"spectral_flow_{tag}.png")
    plt.savefig(p1, dpi=220)
    plt.close(fig)

    # Crowding diagnostic
    fig = plt.figure(figsize=(10, 3.6))
    plt.plot(flow.s, flow.min_spacing, linewidth=1.5)
    plt.xlabel("Interpolation parameter  s")
    plt.ylabel("Min adjacent phase spacing  Δθ_min(s)")
    plt.title(f"Spectral crowding diagnostic ({tag})")
    plt.grid(True, alpha=0.35)
    plt.tight_layout()
    p2 = os.path.join(outdir, f"min_phase_spacing_{tag}.png")
    plt.savefig(p2, dpi=220)
    plt.close(fig)

    return p1, p2


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", type=str, default="latest10", choices=sorted(GRAPHS.keys()))
    ap.add_argument("--K", type=int, default=500)
    ap.add_argument("--T", type=float, default=50.0)
    ap.add_argument("--shots", type=int, default=4096)
    ap.add_argument("--mixer_scale", type=float, default=5.0)
    ap.add_argument("--no_hadamard", action="store_true")
    ap.add_argument("--outdir", type=str, default="outputs")
    ap.add_argument("--topN", type=int, default=20)

    # Spectral flow options
    ap.add_argument("--spectral_flow", action="store_true", help="Compute spectral flow (dense).")
    ap.add_argument("--keep", type=int, default=16, help="How many eigenphase bands to plot.")
    ap.add_argument("--no_unwrap", action="store_true", help="Disable phase unwrapping.")
    ap.add_argument("--quiet_spectral", action="store_true", help="Less spectral progress printing.")
    ap.add_argument("--bruteforce_max_n", type=int, default=16)

    args = ap.parse_args()

    E = GRAPHS[args.graph]
    n = infer_n(E)
    dt = args.T / args.K
    tag = f"{args.graph}_n{n}_K{args.K}_T{args.T:g}_mix{args.mixer_scale:g}"

    print("\n====================")
    print(" MaxCut Digitized-QAA Experiment (Histogram + Spectral Flow)")
    print("====================")
    print(f"Graph: {args.graph}")
    print(f"n = {n}, |E| = {len(E)}")
    print(f"K = {args.K}, T = {args.T}, dt = {dt:.6f}")
    print(f"mixer_scale = {args.mixer_scale}")
    print(f"prepare_plus = {not args.no_hadamard}")
    print(f"shots = {args.shots}")

    brute = brute_force(E, n, max_n=args.bruteforce_max_n)
    if brute is None:
        print(f"\n[bruteforce] Skipped (n={n} > {args.bruteforce_max_n}).")
    else:
        print("\n[bruteforce] Exact optimum:")
        print(f"  C* = {brute.best_cut}")
        print(f"  degeneracy = {brute.degeneracy}")
        for s in brute.best_solutions_lsb0[:min(10, brute.degeneracy)]:
            print("  opt:", s)

    qc = build_digitized_qaa(
        E=E, n=n, K=args.K, T=args.T,
        mixer_scale=args.mixer_scale,
        prepare_plus=not args.no_hadamard,
    )

    counts = run_histogram(qc, shots=args.shots)

    top = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:12]
    print("\n[histogram] Top outcomes (Qiskit: z_{n-1}...z0):")
    for b, c in top:
        print(f"  {b}   {c}")

    print("\n[histogram] Top outcomes as z0..z{n-1} + cut:")
    for b, c in top:
        lsb0 = reverse_qiskit_str(b)
        cv = cut_value(lsb0, E)
        print(f"  {lsb0}   count={c}   cut={cv}")

    if brute is not None:
        opt_set = set(brute.best_solutions_lsb0)
        success = sum(c for b, c in counts.items() if reverse_qiskit_str(b) in opt_set)
        print(f"\n[histogram] Success probability on optimal set = {success/args.shots:.4f}")

    hist_path = save_topN_hist(counts, args.outdir, tag, topN=args.topN)
    print(f"\nSaved readable histogram: {hist_path}")

    if args.spectral_flow:
        if n > 12:
            print("\n[spectral] WARNING: n is large for dense spectral flow. Might be slow or memory-heavy.\n")

        flow = compute_spectral_flow(
            E=E, n=n, K=args.K, T=args.T,
            mixer_scale=args.mixer_scale,
            keep=args.keep,
            unwrap=not args.no_unwrap,
            verbose=not args.quiet_spectral,
        )
        p1, p2 = save_spectral_plots(flow, args.outdir, tag)
        print(f"\nSaved spectral flow bands: {p1}")
        print(f"Saved min phase spacing:  {p2}")

        print("\n[spectral] Summary stats (computed on kept bands):")
        print(f"  min Δθ_min over s = {float(np.min(flow.min_spacing)):.6g}")
        print(f"  median Δθ_min     = {float(np.median(flow.min_spacing)):.6g}")
        print(f"  max Δθ_min        = {float(np.max(flow.min_spacing)):.6g}")

    print("\nDONE.\n")


if __name__ == "__main__":
    main()
