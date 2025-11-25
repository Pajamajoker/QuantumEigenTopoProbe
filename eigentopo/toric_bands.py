# eigentopo/toric_bands.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import math


@dataclass
class ToricBandsResult:
    """
    Result container for toric-code "band" calculation.

    This avoids 2^n x 2^n matrices. Instead, it treats each pair
    (n_e, n_m) = (# of star violations, # of plaquette violations)
    as a separate band:

        E_{n_e,n_m}(s) = J_e (1-s)(N_v - 2 n_e)
                       + J_m     s (N_f - 2 n_m)

    Attributes
    ----------
    s_vals :
        Array of shape (n_steps,) with s in [0,1].
    energies :
        Array of shape (n_steps, n_bands) with energies for each band.
    degeneracies :
        Array of shape (n_bands,) with estimated degeneracy for each band.
    labels :
        Array of shape (n_bands, 2) with integer pairs (n_e, n_m).
    """
    s_vals: np.ndarray
    energies: np.ndarray       # (n_steps, n_bands)
    degeneracies: np.ndarray   # (n_bands,)
    labels: np.ndarray         # (n_bands, 2), rows = (n_e, n_m)


def compute_toric_bands(
    lattice,
    J_e: float = 1.0,
    J_m: float = 1.0,
    n_steps: int = 100,
) -> ToricBandsResult:
    """
    Compute toric-code energy bands on a given lattice without ED.

        H(s) = J_e (1-s) sum_v A_v + J_m s sum_f B_f

    We assume:
      - N_v = number of vertices in the lattice,
      - N_f = number of faces in the lattice.

    An eigenstate is characterised by:
      - n_e stars with eigenvalue -1,
      - n_m plaquettes with eigenvalue -1,

    so its energy is

        E_{n_e,n_m}(s)
          = J_e (1-s)(N_v - 2 n_e)
          + J_m     s (N_f - 2 n_m).

    We loop over all possible (n_e, n_m), build those bands, and
    estimate degeneracy with simple binomial counting:

        degeneracy ~ C(N_v, n_e) * C(N_f, n_m)

    (This overcounts constraints a bit but is fine for plotting.)
    """
    N_v = len(lattice.vertices)
    N_f = len(lattice.faces)

    s_vals = np.linspace(0.0, 1.0, int(n_steps))

    bands = []
    degeneracies = []
    labels = []

    for n_e in range(N_v + 1):
        for n_m in range(N_f + 1):
            # E_{n_e,n_m}(s) for all s
            E_s = (
                J_e * (1.0 - s_vals) * (N_v - 2 * n_e)
                + J_m * s_vals * (N_f - 2 * n_m)
            )
            bands.append(E_s)

            # crude degeneracy estimate: choose which vertices/faces are -1
            deg = math.comb(N_v, n_e) * math.comb(N_f, n_m)
            degeneracies.append(deg)
            labels.append((n_e, n_m))

    energies = np.stack(bands, axis=1)          # (n_steps, n_bands)
    degeneracies = np.asarray(degeneracies, dtype=float)
    labels = np.asarray(labels, dtype=int)

    return ToricBandsResult(
        s_vals=s_vals,
        energies=energies,
        degeneracies=degeneracies,
        labels=labels,
    )
