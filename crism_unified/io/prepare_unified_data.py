
import numpy as np

from crism_unified.io.load_scene_mat import load_scene_cube, iter_usable_scenes
from crism_unified.preprocess.valid_mask import make_valid_mask
from crism_unified.preprocess.mnf import SpatialMNF
from crism_unified.preprocess.standardize import ZScoreStandardizer
from crism_unified.patches.extract_patch_from_scene import extract_patches_from_centers
from crism_unified.splits.group_splits import (
    connected_component_groups,
    split_by_groups,
    split_scenes,
)
from crism_unified.splits.core_class_filter import (
    compute_global_label_support,
    select_core_labels,
)


def scan_scene_labels(manifest_obj, exclude_scenes=None, drop_raw_labels=None):
    drop_raw_labels = set(drop_raw_labels or [])
    records = []
    for sid, data_path, gt_path, _ in iter_usable_scenes(manifest_obj, exclude_scenes):
        data, gt = load_scene_cube(data_path, gt_path)
        valid = make_valid_mask(data, exclude_all_zero=True)
        raw = gt[(gt >= 0) & valid]
        raw = raw[~np.isin(raw, list(drop_raw_labels))]
        records.append({"scene_id": sid, "raw_labels": raw})
    return records


def build_global_label_mapping(scene_records, allowed_raw_labels=None):
    labs = set()
    for rec in scene_records:
        labs.update(np.unique(rec["raw_labels"]).tolist())
    labs = sorted(int(x) for x in labs if x >= 0)
    if allowed_raw_labels is not None:
        allowed = set(int(x) for x in allowed_raw_labels)
        labs = [x for x in labs if x in allowed]
    return {raw: i for i, raw in enumerate(labs)}


def _scene_centers_from_split(gt, valid, raw_to_dense, split_mode, split_cfg, scene_id=None, scene_membership=None):
    ignore_raw = set(k for k in np.unique(gt).tolist() if k not in raw_to_dense)

    if split_mode == "patch_disjoint":
        groups_2d = connected_component_groups(
            gt,
            valid,
            ignore_labels=ignore_raw,
            connectivity=int(split_cfg.get("connectivity", 2)),
            min_group_pixels=int(split_cfg.get("min_group_pixels", 3)),
        )
        centers = np.argwhere(groups_2d >= 0)
        y_raw = gt[centers[:, 0], centers[:, 1]]
        y = np.array([raw_to_dense[int(v)] for v in y_raw], dtype=np.int64)
        g = groups_2d[centers[:, 0], centers[:, 1]]
        tr, va, te = split_by_groups(
            y,
            g,
            train_frac=float(split_cfg["train_frac"]),
            val_frac=float(split_cfg["val_frac"]),
            seed=int(split_cfg.get("seed", 0)),
        )
        return centers[tr], y[tr], centers[va], y[va], centers[te], y[te]

    centers = np.argwhere(valid & np.isin(gt, list(raw_to_dense.keys())))
    y_raw = gt[centers[:, 0], centers[:, 1]]
    y = np.array([raw_to_dense[int(v)] for v in y_raw], dtype=np.int64)
    part = scene_membership.get(scene_id, "skip")

    if part == "train":
        return centers, y, np.zeros((0, 2), dtype=int), np.zeros((0,), dtype=np.int64), np.zeros((0, 2), dtype=int), np.zeros((0,), dtype=np.int64)
    if part == "val":
        return np.zeros((0, 2), dtype=int), np.zeros((0,), dtype=np.int64), centers, y, np.zeros((0, 2), dtype=int), np.zeros((0,), dtype=np.int64)
    if part == "test":
        return np.zeros((0, 2), dtype=int), np.zeros((0,), dtype=np.int64), np.zeros((0, 2), dtype=int), np.zeros((0,), dtype=np.int64), centers, y

    return (
        np.zeros((0, 2), dtype=int), np.zeros((0,), dtype=np.int64),
        np.zeros((0, 2), dtype=int), np.zeros((0,), dtype=np.int64),
        np.zeros((0, 2), dtype=int), np.zeros((0,), dtype=np.int64),
    )


def _select_raw_bands_no_mnf(data, valid, reduced_dim):
    H, W, B = data.shape
    if reduced_dim > B:
        raise ValueError(f"reduced_dim={reduced_dim} cannot exceed raw band count B={B}")

    band_idx = np.linspace(0, B - 1, reduced_dim, dtype=int)
    X_red = np.zeros((H, W, reduced_dim), dtype=np.float32)
    X_red[valid] = data[valid][:, band_idx].astype(np.float32)
    return X_red, band_idx.tolist()


def build_unified_arrays(manifest_obj, cfg, mode="patch_disjoint"):
    exclude_scenes = cfg["data"].get("exclude_scenes", [])
    drop_raw_labels = cfg["data"].get("drop_raw_labels", [0])

    scene_records = scan_scene_labels(
        manifest_obj,
        exclude_scenes=exclude_scenes,
        drop_raw_labels=drop_raw_labels,
    )

    if mode == "scene_disjoint":
        support = compute_global_label_support(scene_records)
        allowed = select_core_labels(
            support,
            min_pixels=int(cfg["data"]["core_filter"]["min_pixels"]),
            min_scenes=int(cfg["data"]["core_filter"]["min_scenes"]),
            exclude_raw_labels=cfg["data"]["core_filter"].get("exclude_raw_labels", []),
        )
    else:
        allowed = None
        support = compute_global_label_support(scene_records)

    raw_to_dense = build_global_label_mapping(scene_records, allowed_raw_labels=allowed)
    scene_ids = [rec["scene_id"] for rec in scene_records]

    if mode == "scene_disjoint":
        tr_s, va_s, te_s = split_scenes(
            scene_ids,
            train_frac=float(cfg["split"]["train_frac"]),
            val_frac=float(cfg["split"]["val_frac"]),
            seed=int(cfg.get("seed", 0)),
        )
        scene_membership = {
            sid: ("train" if sid in tr_s else "val" if sid in va_s else "test")
            for sid in scene_ids
        }
    else:
        scene_membership = None

    X_tr_list, y_tr_list = [], []
    X_va_list, y_va_list = [], []
    X_te_list, y_te_list = [], []

    sid_tr_list, ctr_tr_list = [], []
    sid_va_list, ctr_va_list = [], []
    sid_te_list, ctr_te_list = [], []

    scene_stats = []
    scene_lookup = {}

    use_mnf = bool(cfg["preprocess"].get("use_mnf", True))
    no_mnf_band_indices = None

    for sid, data_path, gt_path, _ in iter_usable_scenes(manifest_obj, exclude_scenes):
        data, gt = load_scene_cube(data_path, gt_path)
        scene_lookup[str(sid)] = {
            "data_path": str(data_path),
            "gt_path": str(gt_path),
        }

        valid = make_valid_mask(
            data,
            exclude_all_zero=bool(cfg["preprocess"].get("valid_exclude_all_zero", True)),
        )
        valid = valid & np.isin(gt, list(raw_to_dense.keys()))

        if int(valid.sum()) < int(cfg["data"].get("min_scene_valid_pixels", 50)):
            continue

        tr_c, y_tr, va_c, y_va, te_c, y_te = _scene_centers_from_split(
            gt,
            valid,
            raw_to_dense,
            mode,
            cfg["split"],
            scene_id=sid,
            scene_membership=scene_membership,
        )

        train_mask = np.zeros(gt.shape, dtype=bool)
        if tr_c.size:
            train_mask[tr_c[:, 0], tr_c[:, 1]] = True

        fit_mask = train_mask if bool(cfg["preprocess"].get("fit_on_train_only", True)) and train_mask.sum() > 0 else valid

        H, W, B = data.shape
        reduced_dim = int(cfg["preprocess"]["reduced_dim"])

        if use_mnf:
            mnf = SpatialMNF(
                n_components=reduced_dim,
                max_noise_samples=int(cfg["preprocess"].get("max_noise_samples", 50000)),
                seed=int(cfg.get("seed", 0)),
            ).fit(data, fit_mask)

            X_red = np.zeros((H, W, reduced_dim), dtype=np.float32)
            X_red[valid] = mnf.transform(data[valid].reshape(-1, B)).astype(np.float32)
        else:
            X_red, band_idx = _select_raw_bands_no_mnf(data, valid, reduced_dim)
            no_mnf_band_indices = band_idx

        std = ZScoreStandardizer().fit(X_red[fit_mask].reshape(-1, X_red.shape[-1]))
        X_red[valid] = std.transform(X_red[valid])

        patch_size = int(cfg["preprocess"]["patch_size"])

        if tr_c.size:
            X_tr_list.append(extract_patches_from_centers(X_red, tr_c, patch_size))
            y_tr_list.append(y_tr)
            sid_tr_list.append(np.array([str(sid)] * len(y_tr), dtype=object))
            ctr_tr_list.append(tr_c.astype(np.int32))

        if va_c.size:
            X_va_list.append(extract_patches_from_centers(X_red, va_c, patch_size))
            y_va_list.append(y_va)
            sid_va_list.append(np.array([str(sid)] * len(y_va), dtype=object))
            ctr_va_list.append(va_c.astype(np.int32))

        if te_c.size:
            X_te_list.append(extract_patches_from_centers(X_red, te_c, patch_size))
            y_te_list.append(y_te)
            sid_te_list.append(np.array([str(sid)] * len(y_te), dtype=object))
            ctr_te_list.append(te_c.astype(np.int32))

        scene_stats.append({
            "scene_id": sid,
            "valid_pixels": int(valid.sum()),
            "train_centers": int(tr_c.shape[0]),
            "val_centers": int(va_c.shape[0]),
            "test_centers": int(te_c.shape[0]),
        })

    def _cat(Xs, ys, pdim):
        if Xs:
            return np.concatenate(Xs, axis=0).astype(np.float32), np.concatenate(ys, axis=0).astype(np.int64)
        return (
            np.zeros((0, pdim, pdim, int(cfg["preprocess"]["reduced_dim"])), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )

    def _cat_meta(sids, ctrs):
        if sids:
            sid_arr = np.concatenate(sids, axis=0)
            ctr_arr = np.concatenate(ctrs, axis=0).astype(np.int32)
            return sid_arr, ctr_arr
        return np.asarray([], dtype=object), np.zeros((0, 2), dtype=np.int32)

    p = int(cfg["preprocess"]["patch_size"])
    X_tr, y_tr = _cat(X_tr_list, y_tr_list, p)
    X_va, y_va = _cat(X_va_list, y_va_list, p)
    X_te, y_te = _cat(X_te_list, y_te_list, p)

    scene_ids_tr, centers_tr = _cat_meta(sid_tr_list, ctr_tr_list)
    scene_ids_va, centers_va = _cat_meta(sid_va_list, ctr_va_list)
    scene_ids_te, centers_te = _cat_meta(sid_te_list, ctr_te_list)

    return {
        "X_tr": X_tr, "y_tr": y_tr,
        "X_va": X_va, "y_va": y_va,
        "X_te": X_te, "y_te": y_te,
        "scene_ids_tr": scene_ids_tr,
        "scene_ids_va": scene_ids_va,
        "scene_ids_te": scene_ids_te,
        "centers_tr": centers_tr,
        "centers_va": centers_va,
        "centers_te": centers_te,
        "scene_lookup": scene_lookup,
        "raw_to_dense": raw_to_dense,
        "scene_stats": scene_stats,
        "label_support": support,
        "mode": mode,
        "preprocess_meta": {
            "use_mnf": use_mnf,
            "reduced_dim": int(cfg["preprocess"]["reduced_dim"]),
            "no_mnf_band_indices": no_mnf_band_indices,
        },
    }
