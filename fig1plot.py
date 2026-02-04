# =========================
# FIG 1: Spectral flow (Panel A) + Flower plot (Panel B)
# Copy-paste this whole cell and run.
# =========================

import numpy as np
import matplotlib.pyplot as plt

# -------------------------
# 0) USER SETTINGS (edit these only)
# -------------------------
# Put YOUR graph here (7 vertices example below; replace with your E list)
n = 7
edges = [
    (0,1),(1,2),(2,3),(3,4),(4,5),(5,6),(6,0),
    (0,3),(1,4),(2,5),(3,6)
]

# Spectral flow grid and plotting choices
S_STEPS = 70          # more steps = smoother curves (70 is safe)
K_PLOT  = 14          # number of tracked branches to show (try 6, 10, 14, 20)
T_PHASE = 9.0         # controls how "wrapped" phases are; bigger = more flower petals
FLOWER_OFFSET = 10.0  # this is your "k + 10" style radial scaling
SEED_BRANCHES = "low_energy"  # "low_energy" recommended; "all" is too messy for n=7

# -------------------------
# 1) Pauli matrices and helpers (inline, no external deps)
# -------------------------
I2 = np.eye(2, dtype=complex)
X  = np.array([[0,1],[1,0]], dtype=complex)
Z  = np.array([[1,0],[0,-1]], dtype=complex)

# Pre-build single-qubit operators (so we don't rebuild Kroneckers repeatedly)
# opX[i] = X acting on qubit i, identity elsewhere (same for Z)
opX = []
opZ = []
for i in range(n):
    matsX = []
    matsZ = []
    for j in range(n):
        matsX.append(X if j == i else I2)
        matsZ.append(Z if j == i else I2)
    A = matsX[0]
    B = matsZ[0]
    for j in range(1, n):
        A = np.kron(A, matsX[j])
        B = np.kron(B, matsZ[j])
    opX.append(A)
    opZ.append(B)

dim = 2**n

# -------------------------
# 2) Build Hamiltonians: Driver Hd and MaxCut cost Hc
#   Hd = sum_i X_i
#   Hc = sum_(i,j in E) (I - Z_i Z_j)/2   (counts cut edges as energy)
# -------------------------
Hd = np.zeros((dim, dim), dtype=complex)
for i in range(n):
    Hd += opX[i]

Hc = np.zeros((dim, dim), dtype=complex)
Id = np.eye(dim, dtype=complex)
for (i, j) in edges:
    Hc += 0.5 * (Id - opZ[i] @ opZ[j])

# -------------------------
# 3) Sweep s in [0,1], diagonalize H(s), and compute eigenphases of U(s)=exp(-i H(s) T)
#   Track branches using eigenvector overlaps so lines don't "jump".
# -------------------------
s_grid = np.linspace(0.0, 1.0, S_STEPS)

# Store: phases_tracked[step, k], and eigenvectors_tracked[step, :, k]
phases_tracked = np.zeros((S_STEPS, dim), dtype=float)
vecs_tracked   = np.zeros((S_STEPS, dim, dim), dtype=complex)

# Step 0
s0 = s_grid[0]
H0 = (1.0 - s0)*Hd + s0*Hc
E0, V0 = np.linalg.eigh(H0)  # columns of V0 are eigenvectors

# Choose which branches to focus on (low-energy is most interpretable)
if SEED_BRANCHES == "low_energy":
    order0 = np.argsort(E0)  # low energy first
else:
    order0 = np.arange(dim)

E0 = E0[order0]
V0 = V0[:, order0]

# Eigenphases from energies
phi0 = np.angle(np.exp(-1j * E0 * T_PHASE))
phases_tracked[0, :] = phi0
vecs_tracked[0, :, :] = V0

# Subsequent steps: reorder by max overlap with previous eigenvectors
for t in range(1, S_STEPS):
    s = s_grid[t]
    H = (1.0 - s)*Hd + s*Hc
    E, V = np.linalg.eigh(H)

    # Start in energy order to keep it stable
    order = np.argsort(E)
    E = E[order]
    V = V[:, order]

    # Overlap matrix between previous tracked eigenvectors and current eigenvectors
    # O[a,b] = |<prev_a | curr_b>|^2
    Prev = vecs_tracked[t-1, :, :]
    O = np.abs(Prev.conj().T @ V)**2

    # Greedy assignment (works well for smooth s-grid; avoids needing scipy Hungarian)
    assigned_cols = np.full(dim, -1, dtype=int)
    used = np.zeros(dim, dtype=bool)

    # For each previous state a, pick best unused current eigenvector
    for a in range(dim):
        b_candidates = np.argsort(-O[a, :])  # descending overlap
        for b in b_candidates:
            if not used[b]:
                assigned_cols[a] = b
                used[b] = True
                break

    V_tr = V[:, assigned_cols]
    E_tr = E[assigned_cols]

    phi = np.angle(np.exp(-1j * E_tr * T_PHASE))
    phases_tracked[t, :] = phi
    vecs_tracked[t, :, :] = V_tr

# Keep only the first K_PLOT branches for plotting (after tracking is done)
K = min(K_PLOT, dim)
phiK = phases_tracked[:, :K]

# Unwrap phases along s to make smooth lines (unwrap along axis=0)
phiK_unwrapped = np.unwrap(phiK, axis=0)

# -------------------------
# 4) PLOT: Panel A (phase flow vs s) + Panel B (flower polar plot)
# -------------------------
fig = plt.figure(figsize=(13, 5))

# Panel A: eigenphase flow
ax1 = plt.subplot(1, 2, 1)
for k in range(K):
    ax1.plot(s_grid, phiK_unwrapped[:, k], linewidth=1.6, label=f"k={k}")
ax1.set_title("Panel A: Tracked eigenphase flow  (U(s)=exp(-i H(s) T))")
ax1.set_xlabel("s")
ax1.set_ylabel("unwrapped eigenphase ϕ(s)")
ax1.grid(True, alpha=0.25)

# Panel B: flower plot (polar) using r = (k + FLOWER_OFFSET) * (s normalized)
ax2 = plt.subplot(1, 2, 2, projection="polar")
s_norm = (s_grid - s_grid.min()) / (s_grid.max() - s_grid.min() + 1e-12)

for k in range(K):
    r = (k + FLOWER_OFFSET) * (0.25 + 0.75*s_norm)   # start a bit away from 0 for aesthetics
    theta = phiK_unwrapped[:, k]
    ax2.plot(theta, r, linewidth=1.6)

ax2.set_title("Panel B: 'Flower' plot (tracked branches in polar coords)")
ax2.set_rticks([])  # hide radius ticks to make it cleaner
ax2.grid(True, alpha=0.25)

plt.tight_layout()
plt.show()

print("DONE ✅ If you want exactly ~6 lines like your screenshot, set K_PLOT=6.")
print("If the flower feels too tight/loose, tune T_PHASE (bigger => more wrapping/petals).")
