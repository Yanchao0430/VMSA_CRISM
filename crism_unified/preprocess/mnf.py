import numpy as np
from scipy import linalg

def _cov(X):
    return np.cov(X, rowvar=False, bias=False)

class SpatialMNF:
    def __init__(self, n_components=30, max_noise_samples=50000, seed=0):
        self.n_components = n_components
        self.max_noise_samples = max_noise_samples
        self.seed = seed
        self.mean_ = None
        self.Wk_ = None

    def fit(self, img, fit_mask2d):
        H, W, B = img.shape
        m = fit_mask2d.astype(bool)
        X = img[m].reshape(-1, B)
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        Rs = _cov(Xc)

        mh = m[:, :-1] & m[:, 1:]
        mv = m[:-1, :] & m[1:, :]
        diff_h = (img[:, 1:, :] - img[:, :-1, :])[mh]
        diff_v = (img[1:, :, :] - img[:-1, :, :])[mv]
        D = np.vstack([diff_h.reshape(-1, B), diff_v.reshape(-1, B)])
        if self.max_noise_samples is not None and D.shape[0] > self.max_noise_samples:
            rng = np.random.default_rng(self.seed)
            idx = rng.choice(D.shape[0], size=self.max_noise_samples, replace=False)
            D = D[idx]
        Rn = _cov(D) / 2.0
        Rn = (Rn + Rn.T) / 2.0 + np.eye(B) * 1e-10
        Rs = (Rs + Rs.T) / 2.0
        evals_n, evecs_n = linalg.eigh(Rn)
        evals_n = np.clip(evals_n, 1e-12, None)
        Wn = evecs_n @ np.diag(1.0 / np.sqrt(evals_n)) @ evecs_n.T
        C = Wn @ Rs @ Wn.T
        evals_c, evecs_c = linalg.eigh(C)
        evecs_c = evecs_c[:, np.argsort(evals_c)[::-1]]
        self.Wk_ = (Wn.T @ evecs_c)[:, : self.n_components]
        return self

    def transform(self, X):
        return (X - self.mean_) @ self.Wk_
