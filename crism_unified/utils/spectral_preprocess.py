from __future__ import annotations

from pathlib import Path
import json
import numpy as np


def load_wavelengths(spec):
    if spec is None:
        return None

    if isinstance(spec, (list, tuple, np.ndarray)):
        arr = np.asarray(spec, dtype=np.float32).reshape(-1)
        return arr

    p = Path(spec)
    if not p.exists():
        raise FileNotFoundError(f"wavelength file not found: {p}")

    if p.suffix.lower() == ".npy":
        return np.load(p).astype(np.float32).reshape(-1)

    if p.suffix.lower() in {".json", ".js"}:
        with open(p, "r", encoding="utf-8") as f:
            obj = json.load(f)
        return np.asarray(obj, dtype=np.float32).reshape(-1)

    # txt/csv fallback
    try:
        arr = np.genfromtxt(str(p), delimiter=",", names=True, dtype=np.float32)
        if getattr(arr, "dtype", None) is not None and arr.dtype.names:
            first_col = arr.dtype.names[0]
            return np.asarray(arr[first_col], dtype=np.float32).reshape(-1)
    except Exception:
        pass

    txt = p.read_text(encoding="utf-8").strip().replace("\n", ",")
    vals = [float(x) for x in txt.split(",") if x.strip()]
    return np.asarray(vals, dtype=np.float32).reshape(-1)


def _endpoint_linear_continuum(spectra: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    # spectra: [..., B]
    b = spectra.shape[-1]
    if b < 2:
        return spectra.astype(np.float32, copy=False)

    start = spectra[..., :1]
    end = spectra[..., -1:]
    t = np.linspace(0.0, 1.0, b, dtype=np.float32)

    shape = [1] * spectra.ndim
    shape[-1] = b
    t = t.reshape(shape)

    continuum = start + (end - start) * t
    continuum = np.where(np.abs(continuum) < eps, eps, continuum)
    out = spectra / continuum
    return out.astype(np.float32, copy=False)


def _cross(o, a, b) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _upper_hull_vertices(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(x)
    x_sorted = x[order].astype(np.float64, copy=False)
    y_sorted = y[order].astype(np.float64, copy=False)

    unique_x = []
    unique_y = []
    i = 0
    while i < x_sorted.size:
        j = i + 1
        while j < x_sorted.size and x_sorted[j] == x_sorted[i]:
            j += 1
        unique_x.append(x_sorted[i])
        unique_y.append(np.nanmax(y_sorted[i:j]))
        i = j

    points = list(zip(unique_x, unique_y))
    if len(points) <= 2:
        hx = np.asarray(unique_x, dtype=np.float64)
        hy = np.asarray(unique_y, dtype=np.float64)
        return hx, hy

    upper = []
    for p in points:
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) >= 0.0:
            upper.pop()
        upper.append(p)

    hx = np.asarray([p[0] for p in upper], dtype=np.float64)
    hy = np.asarray([p[1] for p in upper], dtype=np.float64)
    return hx, hy


def upper_hull_continuum_1d(spectrum: np.ndarray, wavelengths: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    spectrum = np.asarray(spectrum, dtype=np.float32).reshape(-1)
    wavelengths = np.asarray(wavelengths, dtype=np.float32).reshape(-1)
    if wavelengths.size != spectrum.size:
        raise ValueError(
            f"wavelength length {wavelengths.size} does not match spectra bands {spectrum.size}"
        )

    valid = np.isfinite(spectrum) & np.isfinite(wavelengths)
    if valid.sum() < 2:
        continuum = np.full(spectrum.shape, np.nan, dtype=np.float32)
        continuum[valid] = np.where(np.abs(spectrum[valid]) < eps, eps, spectrum[valid])
        return continuum

    x_valid = wavelengths[valid]
    y_valid = spectrum[valid]
    hx, hy = _upper_hull_vertices(x_valid, y_valid)
    continuum = np.interp(
        wavelengths.astype(np.float64),
        hx,
        hy,
        left=hy[0],
        right=hy[-1],
    ).astype(np.float32)
    continuum = np.where(np.abs(continuum) < eps, eps, continuum)
    continuum[~np.isfinite(wavelengths)] = np.nan
    return continuum.astype(np.float32, copy=False)


def _upper_convex_hull_continuum_remove(
    spectra: np.ndarray,
    wavelengths: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    spectra = np.asarray(spectra, dtype=np.float32)
    b = spectra.shape[-1]
    wavelengths = np.asarray(wavelengths, dtype=np.float32).reshape(-1)
    if wavelengths.size != b:
        raise ValueError(f"wavelength length {wavelengths.size} does not match spectra bands {b}")

    flat = spectra.reshape(-1, b)
    out = np.empty_like(flat, dtype=np.float32)
    for i, spec in enumerate(flat):
        continuum = upper_hull_continuum_1d(spec, wavelengths, eps=eps)
        out[i] = spec / continuum
    return out.reshape(spectra.shape).astype(np.float32, copy=False)


def continuum_remove_patch(
    patch: np.ndarray,
    wavelengths=None,
    method: str = "upper_convex_hull",
    eps: float = 1e-6,
) -> np.ndarray:
    # patch [H, W, B]
    return batch_continuum_remove(patch, wavelengths=wavelengths, method=method, eps=eps)


def batch_continuum_remove(
    spectra: np.ndarray,
    wavelengths=None,
    method: str = "upper_convex_hull",
    eps: float = 1e-6,
) -> np.ndarray:
    # spectra: arbitrary batch shape with spectral bands on the last axis.
    method = str(method).strip().lower()
    if method in {"endpoint_linear", "piecewise_linear", "linear"}:
        return _endpoint_linear_continuum(np.asarray(spectra, dtype=np.float32), eps=eps)
    if method in {"upper_convex_hull", "convex_hull", "upper_hull"}:
        if wavelengths is None:
            raise ValueError("wavelengths must be provided for upper_convex_hull continuum removal")
        return _upper_convex_hull_continuum_remove(
            np.asarray(spectra, dtype=np.float32),
            wavelengths=np.asarray(wavelengths, dtype=np.float32),
            eps=eps,
        )
    raise ValueError(f"unknown continuum removal method: {method}")


def intervals_to_band_indices(wavelengths: np.ndarray | None, n_bands: int, intervals):
    """
    情况 1：wavelengths 长度与 n_bands 一致
        -> 按真实波长区间映射

    情况 2：wavelengths 缺失或长度不一致
        -> 退化为按当前谱维均匀切分
           用于 MNF 30-band 过渡版，确保训练链先跑通
    """
    if intervals is None or len(intervals) == 0:
        return [np.arange(n_bands)]

    if wavelengths is None:
        n_groups = len(intervals)
        edges = np.linspace(0, n_bands, n_groups + 1, dtype=int)
        groups = []
        for i in range(n_groups):
            g = np.arange(edges[i], edges[i + 1])
            if g.size > 0:
                groups.append(g)
        return groups if len(groups) > 0 else [np.arange(n_bands)]

    wavelengths = np.asarray(wavelengths, dtype=np.float32).reshape(-1)

    if wavelengths.size != n_bands:
        print(
            f"[WARN] wavelength length {wavelengths.size} does not match n_bands {n_bands}; "
            f"fallback to equal-width band groups."
        )
        n_groups = len(intervals)
        edges = np.linspace(0, n_bands, n_groups + 1, dtype=int)
        groups = []
        for i in range(n_groups):
            g = np.arange(edges[i], edges[i + 1])
            if g.size > 0:
                groups.append(g)
        return groups if len(groups) > 0 else [np.arange(n_bands)]

    band_groups = []
    for a, b in intervals:
        m = np.where((wavelengths >= float(a)) & (wavelengths <= float(b)))[0]
        if m.size > 0:
            band_groups.append(m)

    if len(band_groups) == 0:
        band_groups = [np.arange(n_bands)]

    return band_groups


def extract_diagnostic_intervals(patches: np.ndarray, wavelengths: np.ndarray | None, intervals) -> np.ndarray:
    # patches [N, H, W, B]
    n_bands = int(patches.shape[-1])
    groups = intervals_to_band_indices(wavelengths, n_bands, intervals)
    kept = [patches[..., g] for g in groups]
    out = np.concatenate(kept, axis=-1)
    return out.astype(np.float32, copy=False)


def zscore_per_patch(patches: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mu = patches.mean(axis=-1, keepdims=True)
    sd = patches.std(axis=-1, keepdims=True)
    sd = np.where(sd < eps, eps, sd)
    return ((patches - mu) / sd).astype(np.float32, copy=False)
