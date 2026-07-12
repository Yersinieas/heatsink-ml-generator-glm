"""Closed-loop Bayesian optimizer for heat sink geometry.

Loop:
  1. Propose new params via Bayesian Optimization (Upper Confidence Bound)
  2. GLM predicts R_th (fast surrogate)
  3. Analytical simulator validates (ground truth)
  4. Update GLM with new observation
  5. Export best STL at end
"""
import json
import numpy as np
from pathlib import Path
from tqdm import tqdm
from bayes_opt import BayesianOptimization
from src.glm_model import HeatsinkGLM
from src.thermal_simulator import ThermalSimulator
from src.geometry_generator import HeatsinkGeometry
from src.stl_exporter import export_stl


class ClosedLoopOptimizer:
    """Closed-loop optimizer combining GLM surrogate + Bayesian search."""

    BOUNDS = {
        "n_fins":         (4,   30),
        "fin_height":     (5.0, 60.0),
        "fin_width":      (0.5, 5.0),
        "base_thickness": (2.0, 10.0),
        "fin_pitch":      (2.0, 10.0),
        "base_width":     (30.0, 100.0),
        "base_length":    (30.0, 100.0),
        "k_material":     (0.1, 400.0),
    }

    def __init__(self, n_iterations: int = 30, output_dir: str = "output"):
        self.n_iterations = n_iterations
        self.output_dir = Path(output_dir)
        self.glm = HeatsinkGLM()
        self.sim = ThermalSimulator()
        self.history = []

    def _objective(self, n_fins, fin_height, fin_width, base_thickness,
                   fin_pitch, base_width, base_length, k_material) -> float:
        """Objective function: negative R_th (maximise → minimise R_th)."""
        params = {
            "n_fins": int(round(n_fins)),
            "fin_height": fin_height,
            "fin_width": fin_width,
            "base_thickness": base_thickness,
            "fin_pitch": fin_pitch,
            "base_width": base_width,
            "base_length": base_length,
            "k_material": k_material,
        }
        # Use GLM surrogate for fast evaluation
        if self.glm.is_fitted:
            r_th_pred = self.glm.predict(params)
        else:
            r_th_pred = self.sim.compute_thermal_resistance(params)

        # Validate with simulator every 5th iteration
        if len(self.history) % 5 == 0:
            r_th_true = self.sim.compute_thermal_resistance(params, add_noise=False)
            # Online update: add to training set and refit
            self._update_glm(params, r_th_true)
            r_th_pred = r_th_true

        record = {"params": params, "r_th": r_th_pred}
        self.history.append(record)
        return -r_th_pred   # negate for maximization

    def _update_glm(self, params: dict, r_th: float):
        """Online update: add new observation and refit GLM."""
        x_new = self.glm._params_to_features(params).reshape(1, -1)
        if self.glm.X_train is not None:
            self.glm.X_train = np.vstack([self.glm.X_train, x_new])
            self.glm.y_train = np.append(self.glm.y_train, r_th)
        else:
            self.glm.X_train = x_new
            self.glm.y_train = np.array([r_th])
        if len(self.glm.y_train) >= 10:
            self.glm.pipeline.fit(self.glm.X_train, self.glm.y_train)
            self.glm.is_fitted = True

    def run(self) -> tuple[dict, float]:
        """Run the full closed-loop optimization."""
        print("[1/3] Warming up GLM surrogate...")
        self.glm.generate_training_data(n_samples=200)
        self.glm.fit()

        print(f"[2/3] Running Bayesian optimization ({self.n_iterations} iterations)...")
        optimizer = BayesianOptimization(
            f=self._objective,
            pbounds=self.BOUNDS,
            random_state=42,
            verbose=2,
        )
        optimizer.maximize(
            init_points=10,
            n_iter=self.n_iterations,
        )

        # Extract best result
        best = optimizer.max
        best_params = {k: (int(round(v)) if k == "n_fins" else v)
                       for k, v in best["params"].items()}
        best_r_th = -best["target"]

        # Save full history
        history_path = self.output_dir / "results" / "optimization_history.json"
        history_path.parent.mkdir(parents=True, exist_ok=True)
        with open(history_path, "w") as f:
            json.dump(self.history, f, indent=2)
        print(f"[3/3] History saved → {history_path}")

        # Save GLM model
        self.glm.save(str(self.output_dir / "results" / "glm_model.joblib"))

        return best_params, best_r_th
