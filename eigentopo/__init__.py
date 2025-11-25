# eigentopo/__init__.py

"""
eigentopo: a small toolkit for probing eigenvalue topology
of commuting Pauli Hamiltonians.

Public API:

    from eigentopo import EigenProbe, PauliTerm, ToricLattice

Typical usage:

    from eigentopo import EigenProbe, ToricLattice

    lattice = ToricLattice.cube()
    probe = EigenProbe.toric(lattice=lattice, n_steps=50, T=1.0)
    result = probe.run()
    probe.plot_eigen_trajectories()
"""

from .core import EigenProbe, EigenResult
from .pauli import PauliTerm
from .toric import ToricLattice  # toric.py will define this in MVP
from .toric_bands import ToricBandsResult, compute_toric_bands


__all__ = [
    "EigenProbe",
    "EigenResult",
    "PauliTerm",
    "ToricLattice",
    "ToricBandsResult",
    "compute_toric_bands",
]
