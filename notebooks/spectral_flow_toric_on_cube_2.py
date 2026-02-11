import numpy as np
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

# =========================
# CONFIG (edit this live)
# =========================
CFG = dict(
    # Model
    N_EDGES=12,
    STARS=[[0,3,4],[0,1,5],[1,2,6],[2,3,7],[4,8,11],[5,8,9],[6,9,10],[7,10,11]],
    FACES=[[0,1,2,3],[0,4,5,8],[1,5,6,9],[1,5,6,9],[2,6,7,10],[3,4,7,11],[8,9,10,11]],

    # Sweep / solver
    N_EIG=4,                 # number of eigenvalues to record
    N_STEPS=50,              # number of s points
    S_MIN=0.0,
    S_MAX=1.0,
    ENDPOINT=True,
    ITERS=40,                # iterations per s

    # Reproducibility
    SEED=None,               # set e.g. 0 for deterministic runs; None keeps it random

    # Debug / progress
    VERBOSE=False,           # if True, prints occasional status
    PRINT_EVERY=10,          # print every N iterations (only if VERBOSE=True)
    TQDM_INNER=True,         # show per-s inner iteration progress bars
)


# =========================
# Utility functions (same logic)
# =========================
vbin = np.vectorize(bin)

def bits_count(n):
    return bin(n).count('1')

bits_vcount = np.vectorize(bits_count)

def apply_x_cluster(state, qubits):
    mask = sum(1 << q for q in qubits)
    indices = np.arange(state.size, dtype=np.uint64)
    return state[indices ^ mask]

def apply_z_cluster(state, qubits):
    mask = sum(1 << q for q in qubits)
    indices = np.arange(state.size, dtype=np.uint64)
    flips = np.bitwise_and(indices, mask)
    phases = bits_vcount(flips) & 1
    phase_factors = 1 - 2*phases   # turns {0,1} into {+1,-1}
    return state * phase_factors

def h_on_state(state, d1, d2):
    # d's are lists of stars and faces
    indices = np.arange(state.size, dtype=np.uint64)
    out = (len(d1) + len(d2)) * state

    # applies star operators
    for s in d1:
        mask = sum(1 << q for q in s)
        out += state[indices ^ mask]

    # applies face operators
    for f in d2:
        mask = sum(1 << q for q in f)
        flips = np.bitwise_and(indices, mask)
        phase_factors = 1 - 2 * (bits_vcount(flips) & 1)
        out += state * phase_factors

    return 0.5 * out

def hr_on_state(state, nq):
    out = nq * state
    indices = np.arange(state.size, dtype=np.uint64)
    for n in range(nq):
        mask = 1 << n
        out += state[indices ^ mask]
    return out

def gram_schmidt(Q):
    U = []
    for q in Q:
        v = q
        for u in U:
            coeff = np.vdot(u, q)     # conjugate(u) ⋅ v
            v -= coeff * u
        norm = np.linalg.norm(v)
        if norm < 1e-16:
            raise ValueError("Linearly dependent input vectors.")
        u_new = v / norm
        U.append(u_new)
    return U


# =========================
# Main
# =========================
def main():
    # ---- Config unpack
    n_edges = int(CFG["N_EDGES"])
    dm = 2 ** n_edges
    stars = CFG["STARS"]
    faces = CFG["FACES"]

    n_eig = int(CFG["N_EIG"])
    steps = np.linspace(
        float(CFG["S_MIN"]),
        float(CFG["S_MAX"]),
        num=int(CFG["N_STEPS"]),
        endpoint=bool(CFG["ENDPOINT"]),
    )
    iters = int(CFG["ITERS"])

    # ---- Reproducibility
    if CFG["SEED"] is not None:
        np.random.seed(int(CFG["SEED"]))

    print(f"n_edges={n_edges}, dm={dm}, n_eig={n_eig}, n_steps={len(steps)}, iters={iters}")

    # ---- Output buffers (same as your original)
    data = []
    x = []

    # ---- Outer sweep over s (tqdm)
    for s in tqdm(steps, desc="Sweeping s", total=len(steps)):
        # initialize Q (same)
        RR = np.random.random((n_eig, dm))
        Q = [RR[i] for i in range(n_eig)]

        # inner iterations
        inner_iterable = range(iters)
        if CFG["TQDM_INNER"]:
            inner_iterable = tqdm(inner_iterable, desc=f"iters (s={s:.3f})", leave=False)

        for it in inner_iterable:
            # append H|w> for current subspace vectors (same)
            for w in Q[0:n_eig]:
                v = (1 - s) * hr_on_state(w, n_edges) + s * h_on_state(w, stars, faces)
                Q.append(v)

            # orthonormalize full Q (same)
            Q = gram_schmidt(Q)

            # build projected matrix (same)
            Mat = np.zeros((2 * n_eig, 2 * n_eig))
            for j in range(2 * n_eig):
                v = (1 - s) * hr_on_state(Q[j], n_edges) + s * h_on_state(Q[j], stars, faces)
                for i in range(j, 2 * n_eig):
                    Mat[i, j] = np.vdot(Q[i], v)
                    Mat[j, i] = Mat[i, j]

            # diagonalize (same)
            eg, ev = np.linalg.eigh(Mat)

            # Ritz vectors update (same line you wrote)
            R = []
            for i in range(n_eig):
                V = ev[:, i].T @ Q   # KEEPING EXACTLY as in your original code
                R.append(V)
            Q = R

            # optional verbose logging (does not change algorithm)
            if CFG["VERBOSE"] and ((it + 1) % int(CFG["PRINT_EVERY"]) == 0 or it == 0):
                msg = f"s={s:.3f} it={it+1}/{iters}  eg[:{n_eig}]={np.round(eg[:n_eig], 6)}"
                if CFG["TQDM_INNER"]:
                    inner_iterable.set_postfix_str(msg)
                else:
                    print(msg)

        # record eigenvalues (same)
        for i in range(n_eig):
            x.append(s)
            data.append(eg[i])

    # ---- Plot (same)
    plt.figure()
    plt.scatter(x, data)
    plt.xlabel("s")
    plt.ylabel("eigenvalue")
    plt.title("Spectral Flow (lowest eigenvalues)")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
