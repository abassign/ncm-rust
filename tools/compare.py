"""Compare the tensor dumps of the Rust port with the PyTorch reference.

    python tools/compare.py /tmp/ref /tmp/rust
"""

import pathlib
import sys

import numpy as np

REF = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/ref")
RUST = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else "/tmp/rust")

names = sorted({p.name.rsplit(".", 1)[0] for p in REF.iterdir()})
failures = 0
for name in names:
    ref_path = next(REF.glob(name + ".*"))
    rust_path = next(RUST.glob(name + ".*"), None)
    if rust_path is None:
        print(f"{name:16} MISSING in rust dump")
        failures += 1
        continue
    dt = np.uint32 if ref_path.suffix == ".u32" else np.float32
    ref = np.fromfile(ref_path, dtype=dt)
    rust = np.fromfile(rust_path, dtype=dt)
    if ref.shape != rust.shape:
        print(f"{name:16} shape mismatch ref={ref.shape} rust={rust.shape}")
        failures += 1
        continue
    if dt is np.uint32:
        same = int((ref == rust).sum())
        print(f"{name:16} ids equal {same}/{ref.size}")
        if same != ref.size:
            failures += 1
    else:
        diff = np.abs(ref.astype(np.float64) - rust.astype(np.float64))
        denom = np.maximum(np.abs(ref.astype(np.float64)), 1e-6)
        rel = diff / denom
        print(
            f"{name:16} max|d|={diff.max():.3e} mean|d|={diff.mean():.3e} "
            f"max rel={rel.max():.3e} ref|max|={np.abs(ref).max():.3e}"
        )
        if diff.max() > 2e-2:
            failures += 1

print("FAILURES:", failures)
sys.exit(1 if failures else 0)
