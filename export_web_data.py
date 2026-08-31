"""
Export the convergence grid for the static GitHub Pages build.

`docs/` is served by GitHub Pages, which has no Python runtime, so the browser
build cannot call `roc_data_loader`. It reads one small PNG per slider position
instead, fetched only when that position is selected.

Each PNG is 8-bit grayscale, 150 wide (Vm) by 300 tall (Va), holding the signed
value from the packed grid biased by +128 so it fits an unsigned byte. The
browser subtracts the bias and treats 0 as "neither basin converged".

The web slider carries N_WEB positions rather than the full 1000: a tutorial
does not need thousandth-of-a-step resolution, and 64 keeps the whole export
under a megabyte.
"""
import json
import os

import numpy as np
from PIL import Image

SRC = os.path.join("data", "roc_map_packed.npz")
OUT = os.path.join("docs", "data")
N_WEB = 64
BIAS = 128          # int8 -> uint8; NEITHER (-128) becomes 0


def export(src=SRC, out=OUT, n_web=N_WEB):
    os.makedirs(out, exist_ok=True)
    d = np.load(src, allow_pickle=True)
    combined = d["combined"]
    Z_list = d["Z_list"]

    idx = np.unique(np.linspace(0, combined.shape[0] - 1, n_web).astype(int))
    total = 0
    for j, i in enumerate(idx):
        arr = (combined[i].astype(np.int16) + BIAS).astype(np.uint8)
        path = os.path.join(out, f"roc_{j:03d}.png")
        Image.fromarray(arr, mode="L").save(path, format="PNG", optimize=True)
        total += os.path.getsize(path)

    vmax = int(np.abs(combined[combined != -128]).max())
    manifest = {
        "n": int(len(idx)),
        "bias": BIAS,
        "vmax": vmax,
        "n_vm": int(combined.shape[2]),
        "n_va": int(combined.shape[1]),
        "Vm_range": [float(v) for v in d["Vm_range"]],
        "Va_deg": [float(np.rad2deg(a)) for a in d["Va_range"]],
        "Z": [{"r": float(np.real(Z_list[i])), "x": float(np.imag(Z_list[i]))}
              for i in idx],
        "source_index": [int(i) for i in idx],
    }
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh)

    print(f"{len(idx)} maps -> {out}  ({total/1e6:.2f} MB total, "
          f"{total/len(idx)/1024:.1f} KB each)")
    print(f"grid {manifest['n_va']} Va x {manifest['n_vm']} Vm, vmax {vmax}")


if __name__ == "__main__":
    export()
