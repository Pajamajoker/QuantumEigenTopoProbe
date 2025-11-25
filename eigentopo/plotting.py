# eigentopo/plotting.py

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import matplotlib.pyplot as plt

from .core import EigenResult
from .toric_bands import ToricBandsResult


def plot_eigen_trajectories(
    result: EigenResult,
    radial_separation: bool = True,
    max_steps_in_legend: int = 10,
    radial_scale: float = 1.0,
) -> None:
    """
    Plot eigenvalues in the complex plane across the schedule s.

    Parameters
    ----------
    result :
        EigenResult returned by EigenProbe.run().
    radial_separation :
        If True, multiply eigenvalues at step k by (k+1) so that different
        steps appear on concentric "rings" instead of all on the unit circle.
        This makes topology / motion easier to see.
    max_steps_in_legend :
        To avoid a cluttered legend for large n_steps, only include labels
        for at most this many steps; beyond that, skip labels.
    """
    s_vals = result.s_vals
    eigenvalues_by_step = result.eigenvalues
    n_steps = len(s_vals)

    plt.figure(figsize=(6, 6))

    for k, eigvals in enumerate(eigenvalues_by_step):
        if radial_separation:
            radius = radial_scale * (k + 1)
            scaled = radius * eigvals
        else:
            scaled = eigvals

        x = np.real(scaled)
        y = np.imag(scaled)

        # Limit legend entries
        if k < max_steps_in_legend:
            label = f"s={s_vals[k]:.2f}"
        else:
            label = None

        plt.scatter(x, y, s=10, alpha=0.7, label=label)

    plt.xlabel("Real")
    plt.ylabel("Imag")
    plt.title("Eigenvalue topology across schedule")
    plt.axis("equal")
    plt.grid(True)

    if n_steps <= max_steps_in_legend:
        plt.legend(fontsize=7, bbox_to_anchor=(1.05, 1), loc="upper left")

    plt.tight_layout()
    plt.show()


def plot_schedule(
    s_vals: Iterable[float],
    beta_vals: Optional[Iterable[float]] = None,
    gamma_vals: Optional[Iterable[float]] = None,
    labels: Optional[Iterable[str]] = None,
) -> None:
    """
    Simple helper to visualize a schedule (optional for MVP).

    This is not wired into EigenProbe yet, but you can use it manually in
    notebooks if you compute beta(s), gamma(s) yourself.

    Parameters
    ----------
    s_vals :
        Iterable of s-values in [0,1].
    beta_vals :
        Values of beta(s) if you have them.
    gamma_vals :
        Values of gamma(s) if you have them.
    labels :
        Optional labels for the curves.
    """
    s_vals = np.asarray(list(s_vals), dtype=float)

    plt.figure()
    if beta_vals is not None:
        beta_vals = np.asarray(list(beta_vals), dtype=float)
        plt.plot(s_vals, beta_vals, label=(labels[0] if labels else "beta(s)"))

    if gamma_vals is not None:
        gamma_vals = np.asarray(list(gamma_vals), dtype=float)
        if labels and len(labels) > 1:
            lbl = labels[1]
        else:
            lbl = "gamma(s)"
        plt.plot(s_vals, gamma_vals, label=lbl)

    plt.xlabel("s")
    plt.ylabel("parameter")
    plt.title("Schedule")
    plt.grid(True)
    if beta_vals is not None or gamma_vals is not None:
        plt.legend()
    plt.tight_layout()
    plt.show()

def plot_toric_bands(
    result: ToricBandsResult,
    max_bands: int = 200,
    use_log_deg: bool = True,
) -> None:
    """
    Plot toric-code energy bands E_{n_e,n_m}(s) computed by compute_toric_bands().

    We select at most `max_bands` bands, sorted by degeneracy, and
    draw each as a line in the (s, E) plane. Thick / bright lines
    correspond to more degenerate bands.

    Parameters
    ----------
    result :
        ToricBandsResult produced by compute_toric_bands().
    max_bands :
        Maximum number of bands to plot (otherwise figure becomes too busy).
    use_log_deg :
        If True, colour/width is based on log10(degeneracy+1) instead of raw.
    """
    s = result.s_vals
    E = result.energies          # (n_steps, n_bands)
    deg = result.degeneracies    # (n_bands,)

    n_steps, n_bands = E.shape

    # sort bands by degeneracy (descending), keep top max_bands
    order = np.argsort(deg)[::-1]
    order = order[: min(max_bands, n_bands)]

    E_sel = E[:, order]
    deg_sel = deg[order]

    if use_log_deg:
        weights = np.log10(deg_sel + 1.0)
    else:
        weights = deg_sel.astype(float)

    # normalise weights to [0,1]
    if weights.max() > 0:
        weights = weights / weights.max()
    else:
        weights = np.zeros_like(weights)

    cmap = plt.get_cmap("viridis")

    plt.figure(figsize=(7, 5))

    for j in range(E_sel.shape[1]):
        w = weights[j]
        color = cmap(w)
        lw = 0.5 + 2.0 * w   # thicker for more degenerate
        plt.plot(s, E_sel[:, j], color=color, linewidth=lw, alpha=0.8)

    plt.xlabel("s")
    plt.ylabel("Energy")
    plt.title("Toric code bands (stabilizer approximation)")
    plt.grid(True)
    plt.tight_layout()
    plt.show()
