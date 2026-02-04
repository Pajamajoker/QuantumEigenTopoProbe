#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
MaxCut Digitized-QAA Experiment (All-in-one, Paper-ready)

Outputs:
1) Histogram (top-N), cut values, success probability vs exact optimum.
2) Cumulative spectral flow of U(0->s): eigenphases θ_j(s) for kept bands.
3) Spectral crowding diagnostic: Δθ_min(s) (min adjacent eigenphase spacing on circle).
4) Band tracking:
   - phase-based (greedy on circle), OR
   - overlap-based (greedy max |<v_prev | v_curr>| )  <-- recommended
5) MONODROMY / BAND PERMUTATION (text):
   - computes the permutation mapping bands at s≈0 to bands at s=1
   - prints cycle decomposition + "how nontrivial" it is
6) Optional CSV dumps (phases, min_spacing, permutation).

Notes:
- Dense spectral computations scale as 2^n. n<=10 is fine.
- For plotting clarity, we keep only `--keep` bands (default 16).
- Overlap tracking gives the cleanest "permutation" story.

PowerShell note:
- Do NOT use "\" for line continuation. Use backtick ` or one-line command.

Example:
  python spectral_flow_experiment_allinone.py --graph latest10 --K 240 --T 50 --shots 4096 --mixer_scale 5 ^
      --spectral_flow --keep 16 --track overlap --monodromy --save_csv

(Use ^ in cmd.exe, backtick in PowerShell, or just keep one line.)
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

    "latest5": [(0,1),(1,2),(1,3),(1,4),(2,3),(3,4)],

    "latest7_6_degenerate": [
  (0, 1), (1, 3),(3, 4), (4, 5), (5, 6), (0, 2), (2, 6),
  (1, 5), (0, 4), (1, 2), (3, 2), (4, 2), (2, 5),
]
}

def get_graph_description(graph_key: str, n: int, num_edges: int) -> str:
    """
    Returns a descriptive name for the graph suitable for paper figures.
    """
    descriptions = {
        "latest10": f"10-vertex MaxCut graph (|E|={num_edges})",
        "latest7": f"7-vertex MaxCut graph (|E|={num_edges})",
        "latest5": f"5-vertex MaxCut graph (|E|={num_edges})",
        "latest7_6_degenerate": f"7-vertex MaxCut graph (|E|={num_edges})",
    }
    return descriptions.get(graph_key, f"MaxCut graph: n={n} vertices, |E|={num_edges} edges")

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
# Digitized-QAA schedule + circuit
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

        # Mixer (approx exp(-i beta * Σ X) up to conventions)
        for q in range(n):
            qc.rx(mixer_scale * bk, q)

        # Cost (encodes ZZ couplings)
        for (i, j) in E:
            qc.rzz(-2.0 * gk, i, j)

    return qc

def build_step_unitary(E: List[Edge], n: int, bk: float, gk: float, mixer_scale: float) -> np.ndarray:
    qc_step = QuantumCircuit(n)
    for q in range(n):
        qc_step.rx(mixer_scale * bk, q)
    for (i, j) in E:
        qc_step.rzz(-2.0 * gk, i, j)
    return Operator(qc_step).data

# -----------------------------
# Histogram
# -----------------------------
def run_histogram(qc: QuantumCircuit, shots: int) -> Dict[str, int]:
    qcm = qc.copy()
    qcm.measure(range(qc.num_qubits), range(qc.num_qubits))
    backend = Aer.get_backend("aer_simulator")
    result = backend.run(qcm, shots=shots).result()
    return result.get_counts()

def save_topN_hist(counts: Dict[str, int], outdir: str, tag: str, topN: int = 20, graph_desc: str = "", brute: Optional[BruteForceResult] = None) -> str:
    os.makedirs(outdir, exist_ok=True)
    # Ensure at least (degeneracy + 2) bars if brute force results available
    sorted_counts = sorted(counts.items(), key=lambda x: x[1], reverse=True)
    if brute is not None:
        # Show at least (degeneracy + 2) bars
        min_bars = brute.degeneracy + 2
        topN = max(topN, min_bars)
    
    # Take top topN items
    top = dict(sorted_counts[:topN])
    actual_count = len(top)
    
    fig = plt.figure(figsize=(12, 4.5))
    title = f"Top-{actual_count} measurement outcomes"
    if brute is not None:
        title += f"\nOptimal Cut Value (C*) = {brute.best_cut}, degeneracy = {brute.degeneracy}"
    if graph_desc:
        title += f"\n{graph_desc}"
    plot_histogram(top, title=title)
    plt.tight_layout(pad=3.0)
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
    d = abs(a - b)
    return min(d, 2*np.pi - d)

def min_adjacent_phase_spacing(phases: np.ndarray, eps: float = 1e-12) -> float:
    """
    Minimum spacing between adjacent phases on unit circle.
    """
    ph = np.sort(wrap_to_pi(phases))
    diffs = np.roll(ph, -1) - ph
    diffs = (diffs + 2*np.pi) % (2*np.pi)
    m = float(np.min(diffs))
    return max(m, eps)

def greedy_track_by_phase(prev: np.ndarray, curr: np.ndarray) -> np.ndarray:
    """
    Greedy matching on circle distance between phases.
    prev, curr: shape (keep,)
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

def greedy_track_by_overlap(prev_vecs: np.ndarray, curr_vecs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Greedy matching using max overlap |<v_prev | v_curr>|.
    prev_vecs, curr_vecs: shape (dim, keep) with orthonormal columns (from eig).
    Returns:
      perm: array of length keep such that curr_vecs[:, perm[i]] matches prev_vecs[:, i]
      overlaps: |<v_prev_i | v_curr_{perm[i]}>|
    """
    keep = prev_vecs.shape[1]
    # overlap matrix: M[i,j] = |<prev_i|curr_j>|
    M = np.abs(prev_vecs.conj().T @ curr_vecs)  # (keep, keep)

    used = np.zeros(keep, dtype=bool)
    perm = -np.ones(keep, dtype=int)
    ovs = np.zeros(keep, dtype=float)

    # Greedy: take best remaining pair each step
    for _ in range(keep):
        best = (-1.0, None, None)
        for i in range(keep):
            if perm[i] != -1:
                continue
            for j in range(keep):
                if used[j]:
                    continue
                val = M[i, j]
                if val > best[0]:
                    best = (val, i, j)
        val, i, j = best
        perm[i] = j
        used[j] = True
        ovs[i] = val

    return perm, ovs

def cycle_decomposition(perm: np.ndarray) -> List[List[int]]:
    """
    perm maps i -> perm[i]
    """
    n = len(perm)
    seen = np.zeros(n, dtype=bool)
    cycles = []
    for i in range(n):
        if seen[i]:
            continue
        cur = i
        cyc = []
        while not seen[cur]:
            seen[cur] = True
            cyc.append(cur)
            cur = perm[cur]
        cycles.append(cyc)
    return cycles

@dataclass
class SpectralFlowResult:
    s: np.ndarray                 # (K,)
    phases_plot: np.ndarray        # (K, keep) (optionally unwrapped)
    phases_wrapped: np.ndarray     # (K, keep) wrapped in [-pi,pi]
    min_spacing: np.ndarray        # (K,)
    band_perm_end: Optional[np.ndarray] = None  # mapping start->end
    band_perm_cycles: Optional[List[List[int]]] = None
    overlap_medians: Optional[float] = None

# -----------------------------
# Cumulative spectral flow U(0->s) + monodromy
# -----------------------------
def compute_cumulative_spectral_flow(
    E: List[Edge],
    n: int,
    K: int,
    T: float,
    mixer_scale: float,
    keep: int,
    unwrap: bool,
    track: str,          # "none" | "phase" | "overlap"
    verbose: bool,
) -> SpectralFlowResult:
    dim = 2 ** n
    keep = int(max(1, min(keep, dim)))

    s_vals, beta, gamma, dt = schedule(K, T)
    U_total = np.eye(dim, dtype=complex)

    phases_kept_wrapped = []
    min_spacings = []

    # For overlap tracking, we need eigenvectors for kept bands
    prev_band_phases = None
    prev_band_vecs = None

    # We'll also store the "label permutation" evolution implicitly via tracking.
    # At the end, we’ll compare “label i at start” to “which raw eigen-index at end”.
    # With overlap tracking, the final mapping is meaningful.
    start_basis_labels = np.arange(keep, dtype=int)
    current_raw_indices = None
    start_raw_indices = None

    overlap_values_all = []

    for k in range(K):
        bk = float(beta[k])
        gk = float(gamma[k])

        U_step = build_step_unitary(E, n, bk, gk, mixer_scale)
        U_total = U_step @ U_total

        eigvals, eigvecs = np.linalg.eig(U_total)  # eigvecs columns
        phases = np.angle(eigvals)

        # sort by phase for a deterministic raw ordering
        idx = np.argsort(phases)
        phases_sorted = phases[idx]
        vecs_sorted = eigvecs[:, idx]

        band_phases = wrap_to_pi(phases_sorted[:keep])
        band_vecs = vecs_sorted[:, :keep]

        if k == 0:
            start_raw_indices = idx[:keep].copy()
            current_raw_indices = idx[:keep].copy()

        if track == "phase" and prev_band_phases is not None:
            band_phases = greedy_track_by_phase(prev_band_phases, band_phases)

        elif track == "overlap" and prev_band_vecs is not None:
            perm, ovs = greedy_track_by_overlap(prev_band_vecs, band_vecs)
            band_phases = band_phases[perm]
            band_vecs = band_vecs[:, perm]
            overlap_values_all.append(np.median(ovs))

        prev_band_phases = band_phases.copy()
        prev_band_vecs = band_vecs.copy()

        phases_kept_wrapped.append(band_phases)
        min_spacings.append(min_adjacent_phase_spacing(band_phases))

        if verbose and ((k + 1) % max(1, K // 10) == 0):
            print(f"[spectral] step {k+1}/{K}  s={s_vals[k]:.3f}")

    phases_kept_wrapped = np.array(phases_kept_wrapped)  # (K, keep)
    min_spacings = np.array(min_spacings)

    phases_plot = np.unwrap(phases_kept_wrapped, axis=0) if unwrap else phases_kept_wrapped

    # "Permutation" diagnostic:
    # For overlap-tracking, the band labels are consistent across s.
    # A practical “monodromy” statement: compare order at s≈0 vs s=1 in terms of phase-ranked labels.
    # We'll compute permutation that maps initial phase-order to final phase-order of the tracked bands.
    init_order = np.argsort(phases_kept_wrapped[0])
    final_order = np.argsort(phases_kept_wrapped[-1])
    # perm maps initial-rank -> final-rank by following the same labeled bands
    perm_rank = np.empty(keep, dtype=int)
    for r, band_label in enumerate(init_order):
        # band_label is the label of a line; find where that label ends up in final_order
        perm_rank[r] = int(np.where(final_order == band_label)[0][0])

    cycles = cycle_decomposition(perm_rank)

    overlap_median = float(np.median(overlap_values_all)) if overlap_values_all else None

    return SpectralFlowResult(
        s=s_vals,
        phases_plot=phases_plot,
        phases_wrapped=phases_kept_wrapped,
        min_spacing=min_spacings,
        band_perm_end=perm_rank,
        band_perm_cycles=cycles,
        overlap_medians=overlap_median,
    )

def save_cumulative_spectral_plots(flow: SpectralFlowResult, outdir: str, tag: str, graph_desc: str = "") -> Tuple[str, str]:
    os.makedirs(outdir, exist_ok=True)

    fig = plt.figure(figsize=(11, 5))
    for j in range(flow.phases_plot.shape[1]):
        plt.plot(flow.s, flow.phases_plot[:, j], linewidth=1.2)
    plt.xlabel("Interpolation parameter $s$", fontsize=12)
    plt.ylabel("Eigenphase $\\theta_j(s)$ [rad]", fontsize=12)
    title = "Spectral flow $U(0 \\to s)$"
    if graph_desc:
        title += f"\n{graph_desc}"
    plt.title(title, fontsize=13)
    plt.grid(True, alpha=0.25)
    plt.tight_layout(pad=2.0)
    p1 = os.path.join(outdir, f"spectral_flow_cumulative_{tag}.png")
    plt.savefig(p1, dpi=300)
    plt.close(fig)

    fig = plt.figure(figsize=(11, 3.6))
    plt.plot(flow.s, flow.min_spacing, linewidth=1.7)
    plt.xlabel("Interpolation parameter $s$", fontsize=12)
    plt.ylabel("$\\Delta\\theta_{\\min}(s)$ [rad]", fontsize=12)
    title = "Spectral crowding"
    if graph_desc:
        title += f"\n{graph_desc}"
    plt.title(title, fontsize=13)
    plt.grid(True, alpha=0.25)
    plt.tight_layout(pad=2.0)
    p2 = os.path.join(outdir, f"min_phase_spacing_{tag}.png")
    plt.savefig(p2, dpi=300)
    plt.close(fig)

    return p1, p2

def save_text_summary(
    outdir: str,
    tag: str,
    brute: Optional[BruteForceResult],
    counts: Dict[str, int],
    E: List[Edge],
    shots: int,
    top_print: int,
    flow: Optional[SpectralFlowResult],
    track: str,
) -> str:
    os.makedirs(outdir, exist_ok=True)
    p = os.path.join(outdir, f"summary_{tag}.txt")

    top = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:top_print]

    with open(p, "w", encoding="utf-8") as f:
        f.write("=== MaxCut Digitized-QAA Summary ===\n")
        f.write(f"tag: {tag}\n")
        f.write(f"n: {infer_n(E)}  |E|: {len(E)}\n\n")

        if brute is not None:
            f.write("[bruteforce]\n")
            f.write(f"C* = {brute.best_cut}\n")
            f.write(f"degeneracy = {brute.degeneracy}\n")
            for s in brute.best_solutions_lsb0[:min(10, brute.degeneracy)]:
                f.write(f"opt: {s}\n")
            f.write("\n")

        f.write("[histogram top]\n")
        for b, c in top:
            lsb0 = reverse_qiskit_str(b)
            cv = cut_value(lsb0, E)
            f.write(f"{b}   count={c}   lsb0={lsb0}   cut={cv}\n")

        if brute is not None:
            opt_set = set(brute.best_solutions_lsb0)
            success = sum(c for b, c in counts.items() if reverse_qiskit_str(b) in opt_set)
            f.write(f"\nSuccess probability on optimal set = {success/shots:.6f}\n")

        if flow is not None:
            f.write("\n[spectral]\n")
            f.write(f"track mode = {track}\n")
            f.write(f"min Δθ_min over s = {float(np.min(flow.min_spacing)):.12g}\n")
            f.write(f"median Δθ_min     = {float(np.median(flow.min_spacing)):.12g}\n")
            f.write(f"max Δθ_min        = {float(np.max(flow.min_spacing)):.12g}\n")

            if flow.overlap_medians is not None:
                f.write(f"median( median overlap per step ) = {flow.overlap_medians:.6f}\n")

            # permutation / monodromy
            if flow.band_perm_end is not None and flow.band_perm_cycles is not None:
                f.write("\n[monodromy / band permutation]\n")
                f.write("Permutation is computed as: phase-rank at s≈0 -> phase-rank at s=1 (tracked bands)\n")
                f.write("perm_rank (len=keep):\n")
                f.write(" ".join(map(str, flow.band_perm_end.tolist())) + "\n")
                f.write("cycle decomposition:\n")
                for cyc in flow.band_perm_cycles:
                    f.write("  (" + " ".join(map(str, cyc)) + ")\n")

                nontrivial = sum(1 for cyc in flow.band_perm_cycles if len(cyc) > 1)
                f.write(f"nontrivial cycles count = {nontrivial}\n")

        f.write("\n=== end ===\n")

    return p

def save_csv(flow: SpectralFlowResult, outdir: str, tag: str) -> Tuple[str, str]:
    os.makedirs(outdir, exist_ok=True)
    p1 = os.path.join(outdir, f"phases_{tag}.csv")
    p2 = os.path.join(outdir, f"min_spacing_{tag}.csv")

    # phases CSV: columns = s, theta_0..theta_{keep-1} (wrapped)
    data = np.concatenate([flow.s.reshape(-1, 1), flow.phases_wrapped], axis=1)
    header = ["s"] + [f"theta_{j}" for j in range(flow.phases_wrapped.shape[1])]
    np.savetxt(p1, data, delimiter=",", header=",".join(header), comments="")

    # spacing CSV
    data2 = np.column_stack([flow.s, flow.min_spacing])
    np.savetxt(p2, data2, delimiter=",", header="s,delta_theta_min", comments="")

    return p1, p2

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
    ap.add_argument("--keep", type=int, default=16, help="Number of bands to keep/plot.")
    ap.add_argument("--no_unwrap", action="store_true", help="Disable phase unwrapping.")
    ap.add_argument("--track", type=str, default="overlap", choices=["none", "phase", "overlap"],
                    help="Band tracking mode. overlap is best for permutation/monodromy claims.")
    ap.add_argument("--quiet_spectral", action="store_true")

    # monodromy + dumps
    ap.add_argument("--monodromy", action="store_true", help="Print and save band permutation (cycle decomposition).")
    ap.add_argument("--save_csv", action="store_true", help="Save phases and spacing as CSV.")
    ap.add_argument("--top_print", type=int, default=12, help="How many top outcomes to print into summary text.")

    args = ap.parse_args()

    E = GRAPHS[args.graph]
    n = infer_n(E)
    s_vals, beta, gamma, dt = schedule(args.K, args.T)

    tag = f"{args.graph}_n{n}_K{args.K}_T{args.T:g}_mix{args.mixer_scale:g}"
    graph_desc = get_graph_description(args.graph, n, len(E))

    print("\n====================")
    print(" MaxCut Digitized-QAA Experiment (Paper Harness)")
    print("====================")
    print(f"Graph: {args.graph}")
    print(f"n = {n}, |E| = {len(E)}")
    print(f"K = {args.K}, T = {args.T}, dt = {dt:.6f}")
    print(f"mixer_scale = {args.mixer_scale}")
    print(f"prepare_plus = {not args.no_hadamard}")
    print(f"shots = {args.shots}")
    print(f"tag = {tag}")

    # bruteforce optimum
    brute = brute_force(E, n, max_n=args.bruteforce_max_n)
    if brute is None:
        print(f"\n[bruteforce] Skipped (n={n} > {args.bruteforce_max_n}).")
    else:
        print("\n[bruteforce] Exact optimum:")
        print(f"  C* = {brute.best_cut}")
        print(f"  degeneracy = {brute.degeneracy}")
        for s in brute.best_solutions_lsb0[:min(10, brute.degeneracy)]:
            print("  opt:", s)

    # histogram
    qc = build_digitized_qaa(
        E=E, n=n, K=args.K, T=args.T,
        mixer_scale=args.mixer_scale,
        prepare_plus=not args.no_hadamard,
    )

    counts = run_histogram(qc, shots=args.shots)
    top = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:args.top_print]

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
        print(f"\n[histogram] Success probability on optimal set = {success/args.shots:.6f}")

    hist_path = save_topN_hist(counts, args.outdir, tag, topN=args.topN, graph_desc=graph_desc, brute=brute)
    print(f"\nSaved histogram: {hist_path}")

    flow = None
    if args.spectral_flow:
        if n > 12:
            print("\n[spectral] WARNING: n is large for dense spectral flow. Might be slow.\n")

        flow = compute_cumulative_spectral_flow(
            E=E, n=n, K=args.K, T=args.T,
            mixer_scale=args.mixer_scale,
            keep=args.keep,
            unwrap=not args.no_unwrap,
            track=args.track,
            verbose=not args.quiet_spectral,
        )

        p1, p2 = save_cumulative_spectral_plots(flow, args.outdir, tag, graph_desc=graph_desc)
        print(f"\nSaved spectral flow: {p1}")
        print(f"Saved min spacing:   {p2}")

        print("\n[spectral] Summary stats (kept bands):")
        print(f"  min Δθ_min over s = {float(np.min(flow.min_spacing)):.12g}")
        print(f"  median Δθ_min     = {float(np.median(flow.min_spacing)):.12g}")
        print(f"  max Δθ_min        = {float(np.max(flow.min_spacing)):.12g}")
        if flow.overlap_medians is not None:
            print(f"  median(median overlap per step) = {flow.overlap_medians:.6f}")

        if args.monodromy and flow.band_perm_end is not None and flow.band_perm_cycles is not None:
            print("\n[monodromy / band permutation]")
            print("Permutation: phase-rank at s≈0  ->  phase-rank at s=1 (tracked bands)")
            print("perm_rank:", flow.band_perm_end.tolist())
            print("cycles:")
            for cyc in flow.band_perm_cycles:
                print(" ", cyc)
            nontrivial = sum(1 for cyc in flow.band_perm_cycles if len(cyc) > 1)
            print("nontrivial cycles:", nontrivial)

        if args.save_csv:
            c1, c2 = save_csv(flow, args.outdir, tag)
            print(f"\nSaved CSV phases:    {c1}")
            print(f"Saved CSV spacing:   {c2}")

    # always save a text summary (so you can paste it here)
    summary_path = save_text_summary(
        outdir=args.outdir,
        tag=tag,
        brute=brute,
        counts=counts,
        E=E,
        shots=args.shots,
        top_print=args.top_print,
        flow=flow,
        track=args.track,
    )
    print(f"\nSaved text summary:  {summary_path}")

    print("\nDONE.\n")

if __name__ == "__main__":
    main()
