# roc_data_loader.py
import numpy as np
import numpy.ma as ma

def load_data(filepath="data/roc_data_with_masks.npz"):
    data = np.load(filepath, allow_pickle=True)
    Vm_range = data["Vm_range"]
    Va_range = data["Va_range"]
    Z_values = data["Z_values"]
    Z_list = data["Z_list"]
    All_High = [ma.masked_array(d, m) for d, m in zip(data["All_High_data"], data["All_High_mask"])]
    All_Low  = [ma.masked_array(d, m) for d, m in zip(data["All_Low_data"], data["All_Low_mask"])]
    return Vm_range, Va_range, Z_values, Z_list, All_High, All_Low