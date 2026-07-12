"""Gaussian Linear Model (GLM) surrogate for thermal resistance prediction.

Model equation:
  R_th = β0 + β1*(1/N) + β2*H + β3*W + β4*pitch + β5*(1/k) + ε

Where:
  N     = number of fins
  H     = fin height (mm)
  W     = fin width (mm)
  pitch = fin pitch (mm)
  k     = thermal conductivity (W/m·K)
"""
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from src.thermal_simulator import ThermalSimulator


class HeatsinkGLM:
    """Gaussian Linear Model surrogate using BayesianRidge regression."""

    PARAM_BOUNDS = {
        "n_fins":         (4,   30),
        "fin_height":     (5.0, 60.0),
        "fin_width":      (0.5, 5.0),
        "base_thickness": (2.0, 10.0),
        "fin_pitch":      (2.0, 10.0),
        "base_width":     (30.0, 100.0),
        "base_length":    (30.0, 100.0),
        "k_material":     (0.1, 400.0),
    }

    def __init__(self):
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", BayesianRidge())
        ])
        self.X_train = None
        self.y_train = None
        self.is_fitted = False

    def _params_to_features(self, params: dict) -> np.ndarray:
        """Transform raw params → GLM feature vector."""
        N = params["n_fins"]
        H = params["fin_height"]
        W = params["fin_width"]
        t = params["base_thickness"]
        p = params["fin_pitch"]
        bw = params["base_width"]
        bl = params["base_length"]
        k = params["k_material"]
        return np.array([
            1.0 / max(N, 1),        # 1/N_fins
            H,                       # fin height
            W,                       # fin width
            t,                       # base thickness
            p,                       # pitch
            bw,                      # base width
            bl,                      # base length
            1.0 / max(k, 0.01),     # 1/k
            H * W,                   # interaction: height × width
            N * H,                   # interaction: fins × height
            p / W,                   # aspect ratio: pitch/width
        ])

    def generate_training_data(self, n_samples: int = 500, seed: int = 42) -> pd.DataFrame:
        """Latin Hypercube sample the parameter space, simulate R_th."""
        rng = np.random.default_rng(seed)
        sim = ThermalSimulator()
        rows = []
        print(f"Generating {n_samples} training samples...")
        for _ in range(n_samples):
            params = {}
            for k, (lo, hi) in self.PARAM_BOUNDS.items():
                if k == "n_fins":
                    params[k] = int(rng.integers(lo, hi + 1))
                else:
                    params[k] = float(rng.uniform(lo, hi))
            r_th = sim.compute_thermal_resistance(params)
            row = params.copy()
            row["R_th"] = r_th
            rows.append(row)
        df = pd.DataFrame(rows)
        self.X_train = np.vstack([self._params_to_features(r) for r in rows])
        self.y_train = df["R_th"].values
        print(f"Training data generated. R_th range: [{self.y_train.min():.4f}, {self.y_train.max():.4f}]")
        return df

    def fit(self):
        """Fit the GLM pipeline on generated training data."""
        if self.X_train is None:
            raise RuntimeError("Call generate_training_data() first.")
        scores = cross_val_score(self.pipeline, self.X_train, self.y_train,
                                 cv=5, scoring="r2")
        print(f"CV R² scores: {scores.round(4)} | Mean: {scores.mean():.4f}")
        self.pipeline.fit(self.X_train, self.y_train)
        self.is_fitted = True

    def predict(self, params: dict) -> float:
        """Predict R_th for a given parameter dict."""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        x = self._params_to_features(params).reshape(1, -1)
        return float(self.pipeline.predict(x)[0])

    def predict_std(self, params: dict) -> tuple[float, float]:
        """Return (mean, std) from BayesianRidge posterior."""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted.")
        x = self._params_to_features(params).reshape(1, -1)
        x_scaled = self.pipeline["scaler"].transform(x)
        mean, std = self.pipeline["model"].predict(x_scaled, return_std=True)
        return float(mean[0]), float(std[0])

    def save(self, path: str):
        joblib.dump(self.pipeline, path)
        print(f"GLM model saved → {path}")

    def load(self, path: str):
        self.pipeline = joblib.load(path)
        self.is_fitted = True
        print(f"GLM model loaded ← {path}")
