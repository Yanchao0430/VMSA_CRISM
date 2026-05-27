import numpy as np
from scipy import ndimage
from sklearn.model_selection import GroupShuffleSplit

def connected_component_groups(gt_raw, valid_mask, ignore_labels=None, connectivity=2, min_group_pixels=3):
    ignore_labels = set(ignore_labels or [])
    H, W = gt_raw.shape
    groups = np.full((H, W), -1, dtype=np.int64)
    current_gid = 0
    structure = ndimage.generate_binary_structure(2, connectivity)
    for lab in sorted(np.unique(gt_raw).tolist()):
        if lab in ignore_labels:
            continue
        mask = (gt_raw == lab) & valid_mask
        if mask.sum() == 0:
            continue
        cc, n = ndimage.label(mask, structure=structure)
        for cid in range(1, n + 1):
            cm = (cc == cid)
            if cm.sum() < min_group_pixels:
                continue
            groups[cm] = current_gid
            current_gid += 1
    return groups

def split_by_groups(y, groups, train_frac=0.7, val_frac=0.1, seed=0):
    """
    Robust group-aware split.

    正常情况：
      - 先按 group 切 train / tmp
      - 再把 tmp 切 val / test

    小 group 场景的兜底策略：
      - 1 个 group: 全部进 train
      - 2 个 groups: 1 个 train, 1 个 test, val 为空
      - 3 个 groups: 1 个 train, 1 个 val, 1 个 test
    """
    idx = np.arange(len(y))
    uniq_groups = np.unique(groups)
    n_groups = len(uniq_groups)

    if len(idx) == 0 or n_groups == 0:
        return (
            np.array([], dtype=int),
            np.array([], dtype=int),
            np.array([], dtype=int),
        )

    if n_groups == 1:
        return (
            idx,
            np.array([], dtype=int),
            np.array([], dtype=int),
        )

    if n_groups == 2:
        rng = np.random.default_rng(seed)
        perm_groups = rng.permutation(uniq_groups)
        train_g = perm_groups[:1]
        test_g = perm_groups[1:]
        train_idx = idx[np.isin(groups, train_g)]
        test_idx = idx[np.isin(groups, test_g)]
        return (
            train_idx,
            np.array([], dtype=int),
            test_idx,
        )

    if n_groups == 3:
        rng = np.random.default_rng(seed)
        perm_groups = rng.permutation(uniq_groups)
        train_g = perm_groups[:1]
        val_g = perm_groups[1:2]
        test_g = perm_groups[2:]
        train_idx = idx[np.isin(groups, train_g)]
        val_idx = idx[np.isin(groups, val_g)]
        test_idx = idx[np.isin(groups, test_g)]
        return train_idx, val_idx, test_idx

    gss1 = GroupShuffleSplit(n_splits=1, train_size=train_frac, random_state=seed)
    train_idx, tmp_idx = next(gss1.split(idx, y, groups))

    rem_frac = 1.0 - train_frac
    if rem_frac <= 0 or len(tmp_idx) == 0:
        return train_idx, np.array([], dtype=int), np.array([], dtype=int)

    tmp_groups = groups[tmp_idx]
    uniq_tmp_groups = np.unique(tmp_groups)
    if len(uniq_tmp_groups) == 1:
        return train_idx, np.array([], dtype=int), tmp_idx

    val_rel = val_frac / rem_frac
    val_rel = min(max(val_rel, 1e-6), 1.0 - 1e-6)

    try:
        gss2 = GroupShuffleSplit(n_splits=1, train_size=val_rel, random_state=seed + 1)
        val_sub, test_sub = next(gss2.split(tmp_idx, y[tmp_idx], groups[tmp_idx]))
        val_idx = tmp_idx[val_sub]
        test_idx = tmp_idx[test_sub]
        return train_idx, val_idx, test_idx
    except ValueError:
        rng = np.random.default_rng(seed + 1)
        perm_groups = rng.permutation(uniq_tmp_groups)
        n_val_groups = max(1, int(round(len(uniq_tmp_groups) * val_rel)))
        n_val_groups = min(n_val_groups, len(uniq_tmp_groups) - 1)
        val_g = perm_groups[:n_val_groups]
        test_g = perm_groups[n_val_groups:]
        val_idx = tmp_idx[np.isin(groups[tmp_idx], val_g)]
        test_idx = tmp_idx[np.isin(groups[tmp_idx], test_g)]
        return train_idx, val_idx, test_idx


def split_scenes(scene_ids, train_frac=0.7, val_frac=0.1, seed=0):
    scene_ids = np.array(sorted(scene_ids))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(scene_ids)
    n = len(perm)
    n_tr = max(1, int(round(n * train_frac)))
    n_va = max(1, int(round(n * val_frac)))
    if n_tr + n_va >= n:
        n_va = max(1, n - n_tr - 1)
    tr = perm[:n_tr]
    va = perm[n_tr:n_tr+n_va]
    te = perm[n_tr+n_va:]
    return set(tr.tolist()), set(va.tolist()), set(te.tolist())
