"""
Re-encode the precomputed convergence grid into a form small enough to commit.

The original `data/roc_data_with_masks.npz` is ~810 MB, which is past GitHub's
100 MB file limit, so the repo could never carry it. Almost all of that is
representation rather than information: the per-pixel iteration counts are
integers between 2 and 20 but are stored as float64, once for the high-voltage
basin and again for the low-voltage one, each with its own boolean mask array.

The app never reads those four arrays directly. It calls `combined_map`, which
merges them into a single signed value per pixel -- positive for the
operational basin, negative for the alternative one, and nothing where neither
converged. That is one int8 per pixel, and it compresses well because the
basins are large smooth regions. The result is ~9 MB.

Run this once against a local copy of the large file:

    python pack_roc_data.py

It writes `data/roc_map_packed.npz`, which `roc_data_loader` prefers when
present. The packing is lossless with respect to `combined_map`; the only thing
discarded is which basin won on the rare pixels where both converged, and
`combined_map` already resolved those in favour of the low-voltage basin.
"""
import os
import numpy as np

SRC = os.path.join("data", "roc_data_with_masks.npz")
DST = os.path.join("data", "roc_map_packed.npz")

# Reserved int8 value meaning "neither basin converged from this start".
NEITHER = -128


def pack(src=SRC, dst=DST):
    d = np.load(src, allow_pickle=True)
    hi = np.where(d["All_High_mask"], np.nan, d["All_High_data"])
    lo = np.where(d["All_Low_mask"], np.nan, d["All_Low_data"])

    lim = np.nanmax([np.nanmax(hi), np.nanmax(lo)])
    if lim > 127:
        raise ValueError(f"iteration counts reach {lim}, too large for int8")

    combined = np.full(hi.shape, NEITHER, dtype=np.int8)
    mh, ml = ~np.isnan(hi), ~np.isnan(lo)
    combined[mh] = hi[mh].astype(np.int8)
    # Low overwrites high where both converged, matching combined_map in app.py.
    combined[ml] = -lo[ml].astype(np.int8)

    np.savez_compressed(
        dst,
        combined=combined,
        Vm_range=d["Vm_range"],
        Va_range=d["Va_range"],
        Z_list=d["Z_list"],
        Z_values=d["Z_values"],
    )
    print(f"{src}  {os.path.getsize(src) / 1e6:8.1f} MB")
    print(f"{dst}  {os.path.getsize(dst) / 1e6:8.1f} MB")


if __name__ == "__main__":
    pack()
