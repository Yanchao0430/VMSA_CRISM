from __future__ import annotations

import numpy as np

from crism_unified.io.prepare_unified_data import build_unified_arrays
from crism_unified.utils.spectral_preprocess import (
    load_wavelengths,
    batch_continuum_remove,
    extract_diagnostic_intervals,
    zscore_per_patch,
)


RAW_CANDIDATES = {
    "tr": ["X_tr_raw", "X_tr_orig", "X_tr_reflectance", "X_tr_fullspec"],
    "va": ["X_va_raw", "X_va_orig", "X_va_reflectance", "X_va_fullspec"],
    "te": ["X_te_raw", "X_te_orig", "X_te_reflectance", "X_te_fullspec"],
}


def _pick_source(bundle, split, fallback_key):
    for k in RAW_CANDIDATES[split]:
        if k in bundle:
            return bundle[k], k
    return bundle[fallback_key], fallback_key


def build_unified_arrays_with_physprior(manifest, cfg, mode="patch_disjoint"):
    bundle = build_unified_arrays(manifest, cfg, mode=mode)
    use_cr_branch = bool(cfg.get("model", {}).get("use_cr_branch", True))
    if not use_cr_branch:
        bundle["X_tr_cr"] = bundle["X_tr"]
        bundle["X_va_cr"] = bundle["X_va"]
        bundle["X_te_cr"] = bundle["X_te"]
        bundle["physprior_meta"] = {"source_mode": "disabled", "source_keys": {}}
        return bundle

    spectral_cfg = cfg.get("spectral", {})
    wavelengths = load_wavelengths(spectral_cfg.get("wavelengths", None))
    intervals = spectral_cfg.get(
        "diagnostic_intervals",
        [[1.35, 1.45], [1.85, 1.98], [2.18, 2.38], [2.45, 2.55]],
    )
    continuum_method = spectral_cfg.get("continuum_method", "upper_convex_hull")
    standardize = bool(spectral_cfg.get("zscore_per_patch", True))

    source_keys = {}
    for split, key in [("tr", "X_tr"), ("va", "X_va"), ("te", "X_te")]:
        source, used_key = _pick_source(bundle, split, key)
        source_keys[split] = used_key
        cr = batch_continuum_remove(
            np.asarray(source, dtype=np.float32),
            wavelengths=wavelengths,
            method=continuum_method,
        )
        cr = extract_diagnostic_intervals(cr, wavelengths, intervals)
        if standardize:
            cr = zscore_per_patch(cr)
        bundle[f"X_{split}_cr"] = cr.astype(np.float32, copy=False)

    bundle["physprior_meta"] = {
        "source_mode": "prefer_bundle_raw_else_fallback",
        "source_keys": source_keys,
        "intervals": intervals,
        "wavelengths_loaded": wavelengths is not None,
    }
    return bundle
