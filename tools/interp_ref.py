"""Check the interpolation formulas used by the Rust port against PyTorch.

The NCM codec resamples with `F.interpolate(..., mode="area")` (adaptive-average
bins) and `mode="linear"` (align_corners=False).  `src/ops.rs` reimplements both;
this script is the one-off verification that the formulas match PyTorch exactly.

    podman run --rm -v "$PWD":/w -w /w ncm-ref python tools/interp_ref.py
"""

import torch
import torch.nn.functional as F

x = torch.arange(128, dtype=torch.float32).reshape(1, 1, 128)
for out_len in (8, 16, 24, 40, 52, 64, 76, 92, 108, 128):
    area = F.interpolate(x, size=(out_len,), mode="area")[0, 0]
    in_len = 128
    candidate = []
    for i in range(out_len):
        start = (i * in_len) // out_len
        end = -((-(i + 1) * in_len) // out_len)  # ceil
        candidate.append(x[0, 0, start:end].mean().item())
    candidate = torch.tensor(candidate)
    print("area", out_len, "match", torch.allclose(area, candidate),
          float((area - candidate).abs().max()))

for out_len in (8, 16, 24, 40, 52, 64, 76, 92, 108):
    linear = F.interpolate(x, size=(out_len,), mode="linear")[0, 0]
    candidate = []
    for i in range(out_len):
        src = (i + 0.5) * (128 / out_len) - 0.5
        src = min(max(src, 0.0), 127.0)
        lo = int(src // 1)
        frac = src - lo
        hi = min(lo + 1, 127)
        candidate.append(float(x[0, 0, lo]) * (1 - frac) + float(x[0, 0, hi]) * frac)
    candidate = torch.tensor(candidate)
    print("linear", out_len, "match", torch.allclose(linear, candidate, atol=1e-6),
          float((linear - candidate).abs().max()))
print(torch.__version__)
