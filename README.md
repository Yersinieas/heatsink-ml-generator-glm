# heatsink-ml-generator-glm

A **Gaussian Linear Model (GLM)**-based machine learning pipeline that generates parametric heat sink geometries, exports STL files for 3D printing, and closes the loop via thermal simulation feedback.

## Architecture

```
Parameter Space → GLM Model → Geometry Generator → STL Export
        ↑                                                 ↓
  Bayesian Optimizer ← Performance Scorer ← FEA/Thermal Sim
```

## Features

- Parametric heat sink geometry generation (fin count, height, width, base thickness, spacing)
- Gaussian Linear Model (GLM) surrogate for thermal resistance prediction
- Closed-loop Bayesian optimization to minimize thermal resistance
- STL export ready for FDM 3D printing (Bambu printers compatible)
- VS Code tasks and launch configs included

## Quick Start

```bash
pip install -r requirements.txt
python src/main.py --mode optimize
```

## Modes

| Mode | Command | Description |
|------|---------|-------------|
| Generate | `--mode generate` | Generate STL from given params |
| Train | `--mode train` | Train GLM on dataset |
| Optimize | `--mode optimize` | Run full closed-loop optimization |
| Evaluate | `--mode evaluate` | Score a parameter set |

## Parameter Equation

The thermal resistance model uses:

```
R_th = f(N_fins, H, W, t_base, pitch, k_material)
```

Where the GLM fits coefficients β such that:

```
R_th ≈ β₀ + β₁·(1/N) + β₂·H + β₃·W + β₄·pitch + β₅·k + ε
```

## Output

STLs are written to `output/stl/`. Each file is named by its parameter hash for traceability.

## License

MIT
