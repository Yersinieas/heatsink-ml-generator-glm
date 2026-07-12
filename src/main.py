"""heatsink-ml-generator-glm: Entry point."""
import argparse
import json
from pathlib import Path
from src.glm_model import HeatsinkGLM
from src.geometry_generator import HeatsinkGeometry
from src.thermal_simulator import ThermalSimulator
from src.closed_loop_optimizer import ClosedLoopOptimizer
from src.stl_exporter import export_stl


DEFAULT_PARAMS = {
    "n_fins": 10,
    "fin_height": 30.0,    # mm
    "fin_width": 1.5,      # mm
    "base_thickness": 5.0, # mm
    "fin_pitch": 4.0,      # mm
    "base_width": 60.0,    # mm
    "base_length": 60.0,   # mm
    "k_material": 200.0,   # W/m·K (aluminium ~200, PLA ~0.13)
}


def main():
    parser = argparse.ArgumentParser(description="Heat Sink ML Generator (GLM)")
    parser.add_argument("--mode", choices=["generate", "train", "optimize", "evaluate"],
                        default="generate")
    parser.add_argument("--params", type=str, default=None,
                        help="JSON string or path to params file")
    parser.add_argument("--iterations", type=int, default=30,
                        help="Bayesian optimization iterations")
    parser.add_argument("--output", type=str, default="output",
                        help="Output directory")
    args = parser.parse_args()

    Path(args.output).mkdir(parents=True, exist_ok=True)
    Path(f"{args.output}/stl").mkdir(parents=True, exist_ok=True)
    Path(f"{args.output}/results").mkdir(parents=True, exist_ok=True)

    # Load params
    params = DEFAULT_PARAMS.copy()
    if args.params:
        if Path(args.params).exists():
            with open(args.params) as f:
                params.update(json.load(f))
        else:
            params.update(json.loads(args.params))

    if args.mode == "generate":
        print("[MODE] Geometry generation")
        geo = HeatsinkGeometry(params)
        mesh = geo.build()
        out_path = export_stl(mesh, params, args.output)
        print(f"STL exported → {out_path}")

    elif args.mode == "train":
        print("[MODE] Training GLM")
        glm = HeatsinkGLM()
        glm.generate_training_data(n_samples=500)
        glm.fit()
        glm.save(f"{args.output}/glm_model.joblib")
        print("Model saved.")

    elif args.mode == "optimize":
        print("[MODE] Closed-loop Bayesian optimization")
        optimizer = ClosedLoopOptimizer(
            n_iterations=args.iterations,
            output_dir=args.output
        )
        best_params, best_score = optimizer.run()
        print(f"\nBest thermal resistance: {best_score:.4f} K/W")
        print(f"Best params: {json.dumps(best_params, indent=2)}")
        # Export best geometry
        geo = HeatsinkGeometry(best_params)
        mesh = geo.build()
        out_path = export_stl(mesh, best_params, args.output, prefix="best_")
        print(f"Best STL exported → {out_path}")

    elif args.mode == "evaluate":
        print("[MODE] Evaluate params")
        sim = ThermalSimulator()
        r_th = sim.compute_thermal_resistance(params)
        print(f"Thermal resistance R_th = {r_th:.4f} K/W")


if __name__ == "__main__":
    main()
