import numpy as np

def make_valid_mask(data, exclude_all_zero=True):
    valid = np.isfinite(data).all(axis=-1)
    if exclude_all_zero:
        valid = valid & (np.abs(data).sum(axis=-1) > 0)
    return valid
