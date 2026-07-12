"""Parametric heat sink geometry generator.

Generates a rectangular fin array heat sink as a numpy-stl mesh.
Compatible with FDM 3D printing (Bambu/Prusa/Ender).

Geometry:
  - Rectangular base plate
  - N vertical fins arranged along base_width direction
  - All dimensions in mm
"""
import numpy as np
from stl import mesh as stl_mesh


class HeatsinkGeometry:
    """Builds a numpy-stl mesh for a fin array heat sink."""

    def __init__(self, params: dict):
        self.N = int(params["n_fins"])
        self.H = float(params["fin_height"])       # mm
        self.W = float(params["fin_width"])        # mm
        self.t = float(params["base_thickness"])   # mm
        self.pitch = float(params["fin_pitch"])    # mm — center-to-center
        self.bw = float(params["base_width"])      # mm
        self.bl = float(params["base_length"])     # mm

    def _box_triangles(self, x0, y0, z0, x1, y1, z1):
        """Return 12 triangles (24 vertices) forming a solid box."""
        v = [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],  # bottom
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],  # top
        ]
        faces = [
            [v[0], v[2], v[1]], [v[0], v[3], v[2]],  # bottom
            [v[4], v[5], v[6]], [v[4], v[6], v[7]],  # top
            [v[0], v[1], v[5]], [v[0], v[5], v[4]],  # front
            [v[2], v[3], v[7]], [v[2], v[7], v[6]],  # back
            [v[1], v[2], v[6]], [v[1], v[6], v[5]],  # right
            [v[0], v[4], v[7]], [v[0], v[7], v[3]],  # left
        ]
        return faces

    def build(self) -> stl_mesh.Mesh:
        """Build and return the complete heat sink mesh."""
        all_faces = []

        # --- Base plate ---
        all_faces += self._box_triangles(
            0, 0, 0,
            self.bw, self.bl, self.t
        )

        # --- Fins ---
        total_fin_span = (self.N - 1) * self.pitch + self.W
        x_start = (self.bw - total_fin_span) / 2.0

        for i in range(self.N):
            fx = x_start + i * self.pitch
            all_faces += self._box_triangles(
                fx, 0, self.t,
                fx + self.W, self.bl, self.t + self.H
            )

        n_triangles = len(all_faces)
        sink = stl_mesh.Mesh(np.zeros(n_triangles, dtype=stl_mesh.Mesh.dtype))
        for idx, face in enumerate(all_faces):
            for j, vertex in enumerate(face):
                sink.vectors[idx][j] = vertex

        return sink
