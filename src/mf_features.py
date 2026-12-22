"""Matrix-completion features (MF-as-features, stacked).

MF captures global additive+bilinear structure; GBDT handles piecewise
nonlinearity and only fixes residuals. Train rows use K-fold OOF (no leakage).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import mf as MF

MF_TARGETS = ["V", "v_form", "v_gap_low", "v_vbm", "v_cbm", "e_form", "vbm", "gap", "nonmet"]


class MFAugmenter:
    """Build one 52x52 matrix per X family; output stackable completion features."""

    def __init__(self, k=6, lam=1.0, iters=60, n_folds=5, seed=0):
        self.k = k
        self.lam = lam
        self.iters = iters
        self.n_folds = n_folds
        self.seed = seed

    # ------------------------------------------------------------------
    def fit(self, tr: pd.DataFrame, targets=None):
        self.targets = targets or MF_TARGETS
        self.elems = sorted(set(tr.A) | set(tr.B))
        self.eidx = {e: i for i, e in enumerate(self.elems)}
        n = len(self.elems)
        self.n = n

        # observed cells (one matrix per X) and full-fit matrices
        self.full_mat = {}   # (x, target) -> n x n prediction matrix
        self.oof_val = {}    # (x, target) -> OOF predictions aligned to tr rows
        rng = np.random.default_rng(self.seed)

        for x in sorted(tr.X.unique()):
            sub = tr[tr.X == x]
            a = sub.A.map(self.eidx).to_numpy()
            b = sub.B.map(self.eidx).to_numpy()
            n_cells = len(sub)
            folds = np.array_split(rng.permutation(n_cells), self.n_folds)

            for t in self.targets:
                vals = (sub.gap > 0).astype(float).to_numpy() if t == "nonmet" else sub[t].to_numpy()

                # full fit: score unseen cells
                params = MF.fit_als(a, b, vals, n, n, k=self.k, lam=self.lam, iters=self.iters)
                self.full_mat[(x, t)] = MF.predict_matrix(params, n, n)

                # out-of-fold: score training rows
                oof = np.zeros(n_cells)
                for f in folds:
                    mask = np.ones(n_cells, bool)
                    mask[f] = False
                    p = MF.fit_als(a[mask], b[mask], vals[mask], n, n,
                                   k=self.k, lam=self.lam, iters=self.iters)
                    oof[f] = MF.predict_matrix(p, n, n)[a[f], b[f]]
                self.oof_val[(x, t)] = oof
        return self

    # ------------------------------------------------------------------
    def transform(self, df: pd.DataFrame, use_oof: bool = False) -> pd.DataFrame:
        """use_oof=True requires the same table as fit (training rows)."""
        out = pd.DataFrame(index=df.index)
        a = df.A.map(self.eidx).to_numpy()
        b = df.B.map(self.eidx).to_numpy()
        xs = df.X.to_numpy()

        for t in self.targets:
            col = np.zeros(len(df))
            for x in np.unique(xs):
                m = xs == x
                mat = self.full_mat[(x, t)]
                col[m] = mat[a[m], b[m]]
            if use_oof:
                # OOF arrays align to df[df.X==x] row order; backfill by positions
                for x in np.unique(xs):
                    pos = np.flatnonzero(xs == x)
                    col[pos] = self.oof_val[(x, t)]
            out[f"mf_{t}"] = col

        # derived: recompute penalties from completed physics for a physics-consistent reference
        out["mf_V_from_phys"] = (
            np.maximum(0, (out.mf_e_form - 0.21) / 0.5) ** 2
            + np.maximum(0, (1.4 - out.mf_gap) / 0.5) ** 2
            + np.maximum(0, (out.mf_gap - 3.1) / 0.5) ** 2
            + np.maximum(0, (5.73 - out.mf_vbm) / 0.5) ** 2
            + np.maximum(0, (out.mf_vbm - out.mf_gap - 4.50) / 0.5) ** 2
        )
        return out
