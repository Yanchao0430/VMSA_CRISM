import numpy as np

def extract_patches_from_centers(X_map, centers_rc, patch_size):
    H, W, C = X_map.shape
    pad = patch_size // 2
    X_pad = np.pad(X_map, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    patches = []
    for r, c in centers_rc:
        patches.append(X_pad[r:r+patch_size, c:c+patch_size, :])
    if not patches:
        return np.zeros((0, patch_size, patch_size, C), dtype=np.float32)
    return np.stack(patches).astype(np.float32)
