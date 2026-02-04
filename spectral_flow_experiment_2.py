#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
MaxCut Digitized-QAA Experiment Harness (Histogram + Spectral Flow + Tracking)

What this script does:
1) Builds a digitized QAA/QAOA-style circuit with schedule:
      s_k = linspace(0,1,K)
      dt = T/K
      beta_k  = (1-s_k)*dt
      gamma_k = s_k*dt
   Mixer: RX(mixer_scale * beta_k) on each qubit
   Cost : RZZ(-2 * gamma_k) on each edge
   Optional: prepare_plus (H on all qubits)

2) Runs measurements (AerSimulator) -> top-N histogram + cut values + success probability

3) Spectral analysis options:
   A) Cumulative spectral flow: U_tot(k) = U_step(k) ... U_step(1)
      eigenphases theta_j(s_k) = arg(eigvals(U_tot(k)))
      + crowding diagnostic: min adjacent spacing on the unit circle
   B) Single-step spectral portrait: eigvals(U_step(k)) in complex plane vs s

Key improvements vs naive spectral plots:
- Optional band tracking ("--track_bands") to maintain consistent eigenphase labeling
  across s (greedy matching on the circle).
- Robust min-spacing metric that accounts for circular wrap and numerical tolerance.
- Plots are saved with publication-friendly defaults.

Notes:
- Spectral computations are dense (2^n matrices). n<=10 is fine on laptop.
- If you set K huge (e.g., 500) + spectral flow, it can be slow.

Run examples:
  # Histogram only
  python spectral_flow_experiment_2.py --graph latest10 --K 240 --T 50 --shots 4096 --mixer_scale 5

  # Histogram + cumulative spectral flow (keep 16 bands)
  python spectral_flow_experiment_2.py --graph latest10 --K 240 --T 50 --shots 4096 --mixer_scale 5 \
      --spectral_flow --keep 16 --track_bands

  # Single-step spectral portrait (complex plane)
  python spectral_flow_experiment_2.py --graph latest10 --K 120 --T 50 --mixer_scale 5 --single_step_spectrum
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
# Helpers
# -----------------------------
def infer_n(E: List[Edge]) -> int:
    return max(max(u, v) for (u, v) in E) + 1 if E else 0

def reverse_qiskit_str(s: str) -> str:
    # Qiskit returns z_{n-1}...z0; convert to z0..z_{n-1}
    return s[::-1]

def cut_value(z_lsb0: str, E: List[Edge]) -> int:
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
# Digitized-QAA circuit
# -----------------------------
def schedule(K: int, T: float):
    dt = T / K
    s_vals = np.linspace(0.0, 1.0, K, endpoint=True)
    beta = (1.0 - s_vals) * dt
    gamma = s_vals * dt
    return s_vals, beta, gamma, dt

def build_digitized_qaa(
    E: List[Edge],
    n: int,
    K: int,
    T: float,
    mixer_scale: float = 5.0,
    prepare_plus: bool = True,
) -> QuantumCircuit:
    s_vals, beta, gamma, dt = schedule(K, T)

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
    fig = plt.figure(figsize=(12, 4.5))
    plot_histogram(top, title=f"Top-{topN} measurement outcomes ({tag})")
    plt.tight_layout()
    path = os.path.join(outdir, f"hist_top{topN}_{tag}.png")
    plt.savefig(path, dpi=250)
    plt.close(fig)
    return path

# -----------------------------
# Spectral utilities
# -----------------------------
def wrap_to_pi(x: np.ndarray) -> np.ndarray:
    return (x + np.pi) % (2 * np.pi) - np.pi

def circular_distance(a: float, b: float) -> float:
    # shortest distance between angles a,b on circle
    d = abs(a - b)
    return min(d, 2*np.pi - d)

def min_adjacent_phase_spacing(phases: np.ndarray, eps: float = 1e-12) -> float:
    """
    phases: array of angles (any range).
    Returns minimum spacing between adjacent phases on the unit circle.
    eps avoids returning exact 0 due to numerical ties.
    """
    ph = np.sort(wrap_to_pi(phases))
    diffs = np.roll(ph, -1) - ph
    diffs = (diffs + 2*np.pi) % (2*np.pi)
    m = float(np.min(diffs))
    return max(m, eps)

def greedy_track(prev: np.ndarray, curr: np.ndarray) -> np.ndarray:
    """
    Track bands by greedy matching on the circle.
    prev, curr are arrays of phases (length keep), both in [-pi, pi] (wrapped).
    Returns curr reordered to best match prev.
    """
    prev = np.array(prev, dtype=float)
    curr = np.array(curr, dtype=float)
    used = np.zeros(len(curr), dtype=bool)
    out = np.zeros_like(curr)

    for i, p in enumerate(prev):
        best_j = None
        best_d = 1e9
        for j, c in enumerate(curr):
            if used[j]:
                continue
            d = circular_distance(p, c)
            if d < best_d:
                best_d = d
                best_j = j
        used[best_j] = True
        out[i] = curr[best_j]
    return out

@dataclass
class SpectralFlowResult:
    s: np.ndarray            # (K,)
    phases: np.ndarray       # (K, keep) (unwrapped for plotting)
    min_spacing: np.ndarray  # (K,)

# -----------------------------
# Cumulative spectral flow U(0->s)
# -----------------------------
def compute_cumulative_spectral_flow(
    E: List[Edge],
    n: int,
    K: int,
    T: float,
    mixer_scale: float,
    keep: int,
    unwrap: bool,
    track_bands: bool,
    verbose: bool,
) -> SpectralFlowResult:
    dim = 2 ** n
    keep = int(max(1, min(keep, dim)))

    s_vals, beta, gamma, dt = schedule(K, T)

    U_total = np.eye(dim, dtype=complex)

    phases_kept = []
    min_spacings = []

    prev_band = None

    for k in range(K):
        bk = float(beta[k])
        gk = float(gamma[k])

        qc_step = QuantumCircuit(n)
        for q in range(n):
            qc_step.rx(mixer_scale * bk, q)
        for (i, j) in E:
            qc_step.rzz(-2.0 * gk, i, j)

        U_step = Operator(qc_step).data
        U_total = U_step @ U_total

        eigvals = np.linalg.eigvals(U_total)
        phases = np.angle(eigvals)   # in (-pi, pi]

        # pick keep phases in a reproducible way (sorted), then optionally track
        idx = np.argsort(phases)
        band = phases[idx][:keep]
        band_wrapped = wrap_to_pi(band)

        if track_bands and prev_band is not None:
            band_wrapped = greedy_track(prev_band, band_wrapped)

        prev_band = band_wrapped.copy()

        phases_kept.append(band_wrapped)
        min_spacings.append(min_adjacent_phase_spacing(band_wrapped))

        if verbose and ((k + 1) % max(1, K // 10) == 0):
            print(f"[spectral] step {k+1}/{K}  s={s_vals[k]:.3f}")

    phases_kept = np.array(phases_kept)      # (K, keep) wrapped
    min_spacings = np.array(min_spacings)    # (K,)

    phases_plot = np.unwrap(phases_kept, axis=0) if unwrap else phases_kept
    return SpectralFlowResult(s=s_vals, phases=phases_plot, min_spacing=min_spacings)

def save_cumulative_spectral_plots(flow: SpectralFlowResult, outdir: str, tag: str) -> Tuple[str, str]:
    os.makedirs(outdir, exist_ok=True)

    fig = plt.figure(figsize=(11, 5))
    for j in range(flow.phases.shape[1]):
        plt.plot(flow.s, flow.phases[:, j], linewidth=1.2)
    plt.xlabel("Interpolation parameter  s")
    plt.ylabel("Eigenphase  θ(s)  [radians]")
    plt.title(f"Spectral flow (cumulative U(0→s))  ({tag})")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    p1 = os.path.join(outdir, f"spectral_flow_cumulative_{tag}.png")
    plt.savefig(p1, dpi=300)
    plt.close(fig)

    fig = plt.figure(figsize=(11, 3.6))
    plt.plot(flow.s, flow.min_spacing, linewidth=1.7)
    plt.xlabel("Interpolation parameter  s")
    plt.ylabel("Min adjacent phase spacing  Δθ_min(s)")
    plt.title(f"Spectral crowding diagnostic (kept bands)  ({tag})")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    p2 = os.path.join(outdir, f"min_phase_spacing_{tag}.png")
    plt.savefig(p2, dpi=300)
    plt.close(fig)

    return p1, p2

# -----------------------------
# Single-step spectrum portrait (eigvals(U_step(s)))
# -----------------------------
def compute_single_step_spectrum(
    E: List[Edge],
    n: int,
    K: int,
    T: float,
    mixer_scale: float,
    stride: int = 1,
    verbose: bool = True,
):
    s_vals, beta, gamma, dt = schedule(K, T)

    xs = []
    ys = []
    ss = []

    for k in range(0, K, stride):
        bk = float(beta[k])
        gk = float(gamma[k])

        qc_step = QuantumCircuit(n)
        for q in range(n):
            qc_step.rx(mixer_scale * bk, q)
        for (i, j) in E:
            qc_step.rzz(-2.0 * gk, i, j)

        U_step = Operator(qc_step).data
        eigvals = np.linalg.eigvals(U_step)

        xs.append(np.real(eigvals))
        ys.append(np.imag(eigvals))
        ss.append(s_vals[k])

        if verbose and ((k + 1) % max(1, K // 10) == 0):
            print(f"[single-step] step {k+1}/{K}  s={s_vals[k]:.3f}")

    return np.array(ss), np.array(xs), np.array(ys)

def save_single_step_plot(ss, xs, ys, outdir: str, tag: str) -> str:
    os.makedirs(outdir, exist_ok=True)

    fig = plt.figure(figsize=(7, 7))
    # plot a subset of points for legibility if needed
    for i in range(len(ss)):
        plt.scatter(xs[i], ys[i], s=10, alpha=0.65)
    plt.xlabel("Re( eigenvalue )")
    plt.ylabel("Im( eigenvalue )")
    plt.title(f"Single-step spectrum portrait  eig(U_step(s))  ({tag})")
    plt.grid(True, alpha=0.25)
    plt.axis("equal")
    plt.tight_layout()
    p = os.path.join(outdir, f"single_step_spectrum_{tag}.png")
    plt.savefig(p, dpi=300)
    plt.close(fig)
    return p

# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", type=str, default="latest10", choices=sorted(GRAPHS.keys()))
    ap.add_argument("--K", type=int, default=240)
    ap.add_argument("--T", type=float, default=50.0)
    ap.add_argument("--shots", type=int, default=4096)
    ap.add_argument("--mixer_scale", type=float, default=5.0)
    ap.add_argument("--no_hadamard", action="store_true")
    ap.add_argument("--outdir", type=str, default="outputs")
    ap.add_argument("--topN", type=int, default=20)
    ap.add_argument("--bruteforce_max_n", type=int, default=16)

    # spectral flow options
    ap.add_argument("--spectral_flow", action="store_true", help="Compute cumulative spectral flow (dense).")
    ap.add_argument("--keep", type=int, default=16, help="Number of bands to plot from the full spectrum.")
    ap.add_argument("--no_unwrap", action="store_true", help="Disable phase unwrapping.")
    ap.add_argument("--track_bands", action="store_true", help="Greedy band tracking for cleaner lines.")
    ap.add_argument("--quiet_spectral", action="store_true")

    # single-step portrait option
    ap.add_argument("--single_step_spectrum", action="store_true", help="Plot eigvals(U_step(s)) in complex plane.")
    ap.add_argument("--stride", type=int, default=1, help="Stride for single-step spectrum (e.g., 2 or 5 for speed).")

    args = ap.parse_args()

    E = GRAPHS[args.graph]
    n = infer_n(E)
    s_vals, beta, gamma, dt = schedule(args.K, args.T)
    tag = f"{args.graph}_n{n}_K{args.K}_T{args.T:g}_mix{args.mixer_scale:g}"

    print("\n====================")
    print(" MaxCut Digitized-QAA Experiment (All-in-one)")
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

    # --- histogram experiment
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

    # --- cumulative spectral flow
    if args.spectral_flow:
        if n > 12:
            print("\n[spectral] WARNING: n is large for dense spectral flow. Might be slow/memory-heavy.\n")

        flow = compute_cumulative_spectral_flow(
            E=E, n=n, K=args.K, T=args.T,
            mixer_scale=args.mixer_scale,
            keep=args.keep,
            unwrap=not args.no_unwrap,
            track_bands=args.track_bands,
            verbose=not args.quiet_spectral,
        )
        p1, p2 = save_cumulative_spectral_plots(flow, args.outdir, tag)
        print(f"\nSaved spectral flow (cumulative): {p1}")
        print(f"Saved min phase spacing:         {p2}")

        print("\n[spectral] Summary stats (kept bands):")
        print(f"  min Δθ_min over s = {float(np.min(flow.min_spacing)):.6g}")
        print(f"  median Δθ_min     = {float(np.median(flow.min_spacing)):.6g}")
        print(f"  max Δθ_min        = {float(np.max(flow.min_spacing)):.6g}")

    # --- single-step spectrum portrait
    if args.single_step_spectrum:
        ss, xs, ys = compute_single_step_spectrum(
            E=E, n=n, K=args.K, T=args.T,
            mixer_scale=args.mixer_scale,
            stride=max(1, int(args.stride)),
            verbose=not args.quiet_spectral,
        )
        p = save_single_step_plot(ss, xs, ys, args.outdir, tag)
        print(f"\nSaved single-step spectrum portrait: {p}")

    print("\nDONE.\n")

if __name__ == "__main__":
    main()
