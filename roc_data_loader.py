import numpy as np
import numpy.ma as ma

# Reserved int8 value in the packed file meaning "neither basin converged".
NEITHER = -128


def _load_packed(filepath):
    """
    Read the committed 9 MB grid and rebuild the masked arrays the app expects.

    The packed file stores one signed int8 per pixel instead of two float64
    arrays plus two mask arrays. Splitting it back into a high and a low
    masked array by sign reproduces `combined_map` exactly, because the two
    sides are disjoint by construction.
    """
    d = np.load(filepath, allow_pickle=True)
    combined = d["combined"]
    high_sel = combined > 0
    low_sel = (combined < 0) & (combined != NEITHER)

    All_High, All_Low = [], []
    for i in range(combined.shape[0]):
        c, hs, ls = combined[i], high_sel[i], low_sel[i]
        All_High.append(ma.masked_array(c.astype(float), ~hs))
        All_Low.append(ma.masked_array(-c.astype(float), ~ls))
    return (d["Vm_range"], d["Va_range"], d["Z_values"], d["Z_list"],
            All_High, All_Low)


def load_data(filepath="data/roc_data_with_masks.npz",
              packed="data/roc_map_packed.npz"):
    """
    Load the convergence grid, preferring the small committed file.

    `packed` is the ~9 MB re-encoding produced by `pack_roc_data.py` and is the
    one that ships in the repo. `filepath` is the original ~810 MB export,
    which is gitignored; it is still read if the packed file is absent so a
    local copy keeps working.
    """
    try:
        return _load_packed(packed)
    except FileNotFoundError:
        pass

    data = np.load(filepath, allow_pickle=True)
    Vm_range = data["Vm_range"]
    Va_range = data["Va_range"]
    Z_values = data["Z_values"]
    Z_list = data["Z_list"]
    All_High = [ma.masked_array(d, m) for d, m in
                zip(data["All_High_data"], data["All_High_mask"])]
    All_Low = [ma.masked_array(d, m) for d, m in
               zip(data["All_Low_data"], data["All_Low_mask"])]
    return Vm_range, Va_range, Z_values, Z_list, All_High, All_Low
