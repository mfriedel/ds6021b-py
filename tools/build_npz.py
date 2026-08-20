"""Pack the binary files produced by export_sysdata.R into the .npz data
file shipped inside the Python package.

Usage: python build_npz.py <export_dir> <output.npz>
"""

import json
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    export_dir = Path(sys.argv[1])
    out_path = Path(sys.argv[2])

    manifest = json.loads((export_dir / "manifest.json").read_text())

    arrays: dict[str, np.ndarray] = {}
    for f in export_dir.iterdir():
        if f.suffix == ".f64":
            arrays[f.stem] = np.fromfile(f, dtype="<f8")
        elif f.suffix == ".i32":
            arrays[f.stem] = np.fromfile(f, dtype="<i4")

    # R wrote the matrix column-major
    n, p = manifest["f1_X_dim"]
    arrays["f1_X"] = arrays["f1_X"].reshape((n, p), order="F")

    arrays["f1_X_cols"] = np.array(manifest["f1_X_cols"])
    arrays["f2_features"] = np.array(manifest["f2_features"])
    arrays["f5_cols"] = np.array(manifest["f5_cols"])
    arrays["f5_n_input"] = np.array(int(manifest["f5_n_input"][0]))
    arrays["f5_n_hidden"] = np.array(int(manifest["f5_n_hidden"][0]))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)
    print(f"wrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
