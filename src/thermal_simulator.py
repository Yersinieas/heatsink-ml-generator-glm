"""Analytical thermal resistance model for fin array heat sinks.

Based on extended surface (fin) heat transfer theory:
  R_th = 1 / (η_o * h * A_total)

Where:
  η_o   = overall surface efficiency
  h     = convective heat transfer coefficient (W/m²·K)
  A_total = total heat transfer area
"""
import numpy as np


class ThermalSimulator:
    """Analytical fin array thermal resistance calculator."""

    def __init__(
        self,
        h_conv: float = 25.0,    # W/m²·K — natural convection default
        q_input: float = 10.0,   # W — heat dissipation
        noise_sigma: float = 0.002  # Gaussian noise for sim realism
    ):
        self.h_conv = h_conv
        self.q_input = q_input
        self.noise_sigma = noise_sigma

    def compute_thermal_resistance(self, params: dict, add_noise: bool = True) -> float:
        """Compute R_th [K/W] for given heat sink parameters.

        Parameters
        ----------
        params : dict with keys:
            n_fins, fin_height, fin_width, base_thickness,
            fin_pitch, base_width, base_length, k_material
        add_noise : bool
            Add small Gaussian noise to simulate measurement uncertainty.
        """
        N = params["n_fins"]
        H = params["fin_height"] * 1e-3     # m
        W = params["fin_width"] * 1e-3      # m
        t = params["base_thickness"] * 1e-3 # m
        p = params["fin_pitch"] * 1e-3      # m
        bw = params["base_width"] * 1e-3    # m
        bl = params["base_length"] * 1e-3   # m
        k = params["k_material"]             # W/m·K

        # Fin parameter m = sqrt(2h / k*t_fin)
        m = np.sqrt(2 * self.h_conv / (k * W))
        # Fin efficiency η_fin = tanh(m*H) / (m*H)
        mH = m * H
        eta_fin = np.tanh(mH) / (mH + 1e-9)
        eta_fin = np.clip(eta_fin, 0.1, 1.0)

        # Areas
        A_fin = 2 * H * bl         # one fin: both sides
        A_base = bw * bl           # unfinned base area
        A_fins_total = N * A_fin
        A_unfinned = A_base - N * W * bl
        A_total = A_fins_total + max(A_unfinned, 0.0)

        # Overall surface efficiency
        eta_o = 1 - (N * A_fin / (A_total + 1e-12)) * (1 - eta_fin)
        eta_o = np.clip(eta_o, 0.05, 1.0)

        # Convective thermal resistance
        R_conv = 1.0 / (eta_o * self.h_conv * (A_total + 1e-12))

        # Conductive resistance through base
        R_cond = t / (k * bw * bl + 1e-12)

        R_th = R_conv + R_cond

        if add_noise and self.noise_sigma > 0:
            R_th += np.random.normal(0, self.noise_sigma)

        return max(float(R_th), 0.001)

    def score_params(self, params: dict) -> float:
        """Return negative R_th for maximization objectives."""
        return -self.compute_thermal_resistance(params, add_noise=False)
