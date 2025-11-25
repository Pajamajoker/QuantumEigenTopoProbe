# eigentopo/toric.py

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class ToricLattice:
    """
    Simple container for a toric / surface-code style lattice.

    In the MVP, we only implement a cube.

    Attributes
    ----------
    vertices :
        List of vertex labels (typically ints 0..N-1).
    edges :
        List of (v1, v2) pairs. Each edge corresponds to ONE qubit.
        Edge index in this list = qubit index for toric code.
    faces :
        List of faces, where each face is a list of edge indices
        forming the boundary of that face.
    """
    vertices: List[int]
    edges: List[Tuple[int, int]]
    faces: List[List[int]]

    @property
    def n_edges(self) -> int:
        """Number of edges == number of qubits for toric code."""
        return len(self.edges)

    @classmethod
    def cube(cls) -> "ToricLattice":
        """
        Return a ToricLattice describing a cube.

        Vertices are numbered 0..7.
        Edges are numbered 0..11 and used as qubit indices.
        Faces are given as lists of edge indices (boundary edges).
        """
        # 8 vertices of the cube (labels)
        vertices = list(range(8))

        # 12 edges: bottom square, top square, 4 vertical pillars
        # index: (v1, v2)
        edges = [
            # bottom square (z = 0)
            (0, 1),  # e0
            (1, 2),  # e1
            (2, 3),  # e2
            (3, 0),  # e3

            # top square (z = 1)
            (4, 5),  # e4
            (5, 6),  # e5
            (6, 7),  # e6
            (7, 4),  # e7

            # vertical edges
            (0, 4),  # e8
            (1, 5),  # e9
            (2, 6),  # e10
            (3, 7),  # e11
        ]

        # 6 faces, each face = list of edge indices around that face
        faces = [
            # bottom face (0-1-2-3)
            [0, 1, 2, 3],

            # top face (4-5-6-7)
            [4, 5, 6, 7],

            # side faces (order chosen consistently, but any cyclic order is fine)
            # Face: 0-1-5-4
            [0, 9, 4, 8],

            # Face: 1-2-6-5
            [1, 10, 5, 9],

            # Face: 2-3-7-6
            [2, 11, 6, 10],

            # Face: 3-0-4-7
            [3, 8, 7, 11],
        ]

        return cls(vertices=vertices, edges=edges, faces=faces)

    @classmethod
    def icosahedron(cls) -> "ToricLattice":
        """
        Minimal icosahedron lattice for band calculations.

        We only need:
          - 12 vertices
          - 20 faces

        For the stabilizer-band approximation in compute_toric_bands(),
        ONLY len(vertices) and len(faces) are used. The specific edges
        and which edges belong to which face are not needed there.

        So here we just create:
          - vertices: [0..11]
          - edges: a dummy list of length 30
          - faces: a list of 20 empty lists (placeholders)

        If later you want an exact toric-code Hamiltonian on the
        icosahedron for brute-force ED, you will need to fill in the
        true edge and face structure. For band plots, this is enough.
        """
        N_v = 12
        N_f = 20
        N_e = 30

        vertices = list(range(N_v))

        # dummy edges and faces; counts are what matter for bands
        edges = [(0, 0)] * N_e
        faces = [[] for _ in range(N_f)]

        return cls(vertices=vertices, edges=edges, faces=faces)

    @classmethod
    def tetrahedron(cls) -> "ToricLattice":
        """
        Minimal tetrahedron lattice.

        Platonic solid data:
          - 4 vertices
          - 6 edges
          - 4 faces

        For the stabilizer-band approximation we only care about
        N_v = 4 and N_f = 4, so edges/faces can be dummies.
        """
        N_v = 4
        N_e = 6
        N_f = 4

        vertices = list(range(N_v))
        edges = [(0, 0)] * N_e
        faces = [[] for _ in range(N_f)]

        return cls(vertices=vertices, edges=edges, faces=faces)

    @classmethod
    def octahedron(cls) -> "ToricLattice":
        """
        Minimal octahedron lattice.

        Platonic solid data:
          - 6 vertices
          - 12 edges
          - 8 faces
        """
        N_v = 6
        N_e = 12
        N_f = 8

        vertices = list(range(N_v))
        edges = [(0, 0)] * N_e
        faces = [[] for _ in range(N_f)]

        return cls(vertices=vertices, edges=edges, faces=faces)

    @classmethod
    def dodecahedron(cls) -> "ToricLattice":
        """
        Minimal dodecahedron lattice.

        Platonic solid data:
          - 20 vertices
          - 30 edges
          - 12 faces
        """
        N_v = 20
        N_e = 30
        N_f = 12

        vertices = list(range(N_v))
        edges = [(0, 0)] * N_e
        faces = [[] for _ in range(N_f)]

        return cls(vertices=vertices, edges=edges, faces=faces)

    @classmethod
    def soccer_ball(cls) -> "ToricLattice":
        """
        Truncated icosahedron ("soccer ball") lattice.

        Well-known counts:
          - 60 vertices
          - 90 edges
          - 32 faces (12 pentagons + 20 hexagons)

        Again, for band plots we only need counts.
        """
        N_v = 60
        N_e = 90
        N_f = 32

        vertices = list(range(N_v))
        edges = [(0, 0)] * N_e
        faces = [[] for _ in range(N_f)]

        return cls(vertices=vertices, edges=edges, faces=faces)
