"""STL export utilities for 3D printing."""
import hashlib
import json
from pathlib import Path
from stl import mesh as stl_mesh


def params_hash(params: dict) -> str:
    """Generate a short hash from parameter dict for unique file naming."""
    s = json.dumps(params, sort_keys=True)
    return hashlib.md5(s.encode()).hexdigest()[:8]


def export_stl(
    mesh: stl_mesh.Mesh,
    params: dict,
    output_dir: str,
    prefix: str = ""
) -> str:
    """Save mesh as STL and return the file path."""
    stl_dir = Path(output_dir) / "stl"
    stl_dir.mkdir(parents=True, exist_ok=True)
    h = params_hash(params)
    filename = f"{prefix}heatsink_{h}.stl"
    filepath = stl_dir / filename
    mesh.save(str(filepath))
    # Save companion params JSON
    json_path = stl_dir / f"{prefix}heatsink_{h}_params.json"
    with open(json_path, "w") as f:
        json.dump(params, f, indent=2)
    return str(filepath)
