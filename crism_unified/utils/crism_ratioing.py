from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.io import loadmat

from crism_unified.utils.spectral_preprocess import load_wavelengths

# Adapted from Plebani et al. toolkit logic: along-track / same-column ratioing
# with blandness ranking and top-k denominator averaging.

BLAND_BAND_RANGES_248 = [(4, 95), (109, 145), (159, 248)]


def _flatten_band_ranges(ranges: Iterable[tuple[int, int]]) -> np.ndarray:
    arr = []
    for a, b in ranges:
        arr.extend(range(int(a), int(b)))
    return np.asarray(arr, dtype=np.int32)


BLAND_FEATURE_BANDS = _flatten_band_ranges(BLAND_BAND_RANGES_248)


@dataclass
class BlandnessModel:
    mean: np.ndarray
    scale: np.ndarray
    feature_bands: np.ndarray


def fit_blandness_model(bland_mat_path: str | Path, wavelengths_path: str | Path | None = None) -> BlandnessModel:
    data = loadmat(str(bland_mat_path))
    pixspec = np.asarray(data['pixspec'], dtype=np.float32)
    if wavelengths_path is not None:
        n_bands = len(load_wavelengths(str(wavelengths_path)))
    else:
        n_bands = 248
    pixspec = pixspec[:, :n_bands]
    feats = pixspec[:, BLAND_FEATURE_BANDS]
    mean = np.nanmedian(feats, axis=0).astype(np.float32)
    scale = np.nanmedian(np.abs(feats - mean), axis=0).astype(np.float32)
    scale = np.where(scale < 1e-4, 1e-4, scale)
    return BlandnessModel(mean=mean, scale=scale, feature_bands=BLAND_FEATURE_BANDS.copy())


def compute_blandness_scores(cube248: np.ndarray, model: BlandnessModel, valid_mask: np.ndarray | None = None) -> np.ndarray:
    feats = cube248[:, :, model.feature_bands]
    z = (feats - model.mean[None, None, :]) / model.scale[None, None, :]
    score = -np.mean(z * z, axis=2)  # higher is blander
    invalid = ~np.isfinite(score)
    if valid_mask is not None:
        invalid |= ~valid_mask
    score[invalid] = -np.inf
    return score.astype(np.float32)


def _y_slice(idx: int, nrows: int, win: int) -> np.ndarray:
    if idx < win:
        slices = np.r_[0:max(0, idx-1), min(nrows, idx+2):min(nrows, 2*win-1)]
    elif idx >= nrows - win:
        slices = np.r_[max(0, nrows-2*win):max(0, idx-1), min(nrows, idx+2):nrows-1]
    else:
        slices = np.r_[idx-win+1:idx-1, idx+2:idx+win]
    return np.asarray(slices, dtype=np.int32)


def pick_bland_denominator(
    cube248: np.ndarray,
    bland_scores: np.ndarray,
    row: int,
    col: int,
    window: int = 50,
    size: int = 3,
    col_fallback: int = 2,
    min_score_quantile: float = 0.85,
):
    nrows, ncols, _ = cube248.shape
    min_score = np.nanquantile(bland_scores[np.isfinite(bland_scores)], min_score_quantile) if np.isfinite(bland_scores).any() else -np.inf
    for dc in range(0, int(col_fallback) + 1):
        cols = [col] if dc == 0 else [c for c in (col-dc, col+dc) if 0 <= c < ncols]
        for cc in cols:
            rows = _y_slice(int(row), nrows, int(window))
            if rows.size < size:
                continue
            s = bland_scores[rows, cc]
            ok = np.isfinite(s) & (s >= min_score)
            if ok.sum() >= size:
                cand_rows = rows[ok]
                cand_scores = s[ok]
                top = np.argsort(-cand_scores)[:size]
                yb = cand_rows[top]
                den = cube248[yb, cc, :].mean(axis=0)
                if np.isfinite(den).all() and np.sum(den) > 0:
                    coords = np.stack([yb, np.full_like(yb, cc)], axis=1)
                    return den.astype(np.float32), coords.astype(np.int32)
    return None, None


def ratio_masked_pixels(
    cube248: np.ndarray,
    coords_rc: np.ndarray,
    bland_scores: np.ndarray,
    window: int = 50,
    size: int = 3,
    col_fallback: int = 2,
    min_score_quantile: float = 0.85,
):
    ratioed = np.zeros((len(coords_rc), cube248.shape[-1]), dtype=np.float32)
    dens = np.zeros_like(ratioed)
    out_coords = []
    found = np.zeros(len(coords_rc), dtype=bool)
    for i, rc in enumerate(coords_rc):
        r, c = int(rc[0]), int(rc[1])
        den, den_coords = pick_bland_denominator(
            cube248, bland_scores, r, c,
            window=window, size=size,
            col_fallback=col_fallback,
            min_score_quantile=min_score_quantile,
        )
        if den is None:
            continue
        den = np.where(np.abs(den) < 1e-6, 1e-6, den)
        ratioed[i] = cube248[r, c, :] / den
        dens[i] = den
        out_coords.append(den_coords[None, ...])
        found[i] = True
    coords_out = np.concatenate(out_coords, axis=0) if len(out_coords) else np.zeros((0, size, 2), dtype=np.int32)
    return ratioed, dens, coords_out, found
