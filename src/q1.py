"""Q1: V proxy models (refactored).

All candidates share fit(df)/predict(df) with internal features (no leakage);
main eval on 03 (unseen (A,B) pairs), robustness via grouped GroupKFold on 02.
"""

from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dpcommon as C

warnings.filterwarnings("ignore")

TERMS = ["v_form", "v_gap_low", "v_gap_high", "v_vbm", "v_cbm"]


# ---------------------------------------------------------------------------
# Feature building (with fitted state)
# ---------------------------------------------------------------------------
class Features:
    """Composition -> features; training table uses OOF encoding when enabled."""

    def __init__(self):
        self.enc = None
        self.elem = C.element_table()
        self._key = None

    def fit(self, df):
        self.enc = C.fit_encoders(df)
        self._key = C.fingerprint(df) if C.USE_OOF_ENC else None
        return self

    def transform(self, df):
        if self._key is not None and C.fingerprint(df) == self._key:
            return C.build_features_oof(df, self.elem)
        return C.build_features(df, self.enc, self.elem)


def _lgb_reg(seed=42, n=1200, leaves=31, lr=0.03):
    from lightgbm import LGBMRegressor

    return LGBMRegressor(
        n_estimators=n, learning_rate=lr, num_leaves=leaves,
        min_child_samples=20, subsample=0.9, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, verbose=-1,
    )


def _lgb_clf(seed=42):
    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        n_estimators=900, learning_rate=0.03, num_leaves=31,
        min_child_samples=30, subsample=0.9, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=1.0, random_state=seed,
        verbose=-1, is_unbalance=True,
    )


SEEDS = (42, 7, 2026)


# ---------------------------------------------------------------------------
# Model 1: direct V regression
# ---------------------------------------------------------------------------
class DirectV:
    name = "DirectV (LGBM→V)"

    def __init__(self, seeds=SEEDS):
        self.seeds = seeds
        self.fb = Features()

    def fit(self, df):
        X = self.fb.fit(df).transform(df)
        y = df["V"].to_numpy()
        self.models = [_lgb_reg(s).fit(X, y) for s in self.seeds]
        return self

    def predict(self, df):
        X = self.fb.transform(df)
        return np.mean([m.predict(X) for m in self.models], axis=0)


# ---------------------------------------------------------------------------
# Model 2: regress each of the 5 terms, then sum
# ---------------------------------------------------------------------------
class Terms:
    """V̂ = Σ_i E[v_i | composition]; sums per-term conditional means, no distributional assumption."""

    name = "Terms (5×惩罚逐项回归)"

    def __init__(self, seeds=SEEDS):
        self.seeds = seeds
        self.fb = Features()

    def fit(self, df):
        X = self.fb.fit(df).transform(df)
        self.models = {}
        for t in TERMS:
            y = df[t].to_numpy()
            self.models[t] = [_lgb_reg(s).fit(X, y) for s in self.seeds]
        return self

    def predict(self, df, detail=False):
        X = self.fb.transform(df)
        parts = {}
        for t in TERMS:
            # Each term is physics >= 0 ([max(0,.)]^2) but GBDT can extrapolate
            # negative, so clip each term at 0 before summing to avoid V̂ < 0.
            parts[t] = np.maximum(0.0, np.mean([m.predict(X) for m in self.models[t]], axis=0))
        total = np.sum([parts[t] for t in TERMS], axis=0)
        return (total, parts) if detail else total


# ---------------------------------------------------------------------------
# Model 3: physics decomposition + Monte Carlo
# ---------------------------------------------------------------------------
class DecompMC:
    name = "DecompMC (分类+物理量回归+MC)"

    def __init__(self, seeds=SEEDS, n_mc=1500, rng_seed=1):
        self.seeds = seeds
        self.n_mc = n_mc
        self.rng_seed = rng_seed
        self.fb = Features()

    def _sigma(self, X, df):
        """Estimate residual scale via 4-fold grouped CV."""
        from sklearn.model_selection import GroupKFold

        out = {}
        groups = df["pair"].to_numpy()
        for tgt in ("e_form", "vbm"):
            y = df[tgt].to_numpy()
            res = []
            for trn, te in GroupKFold(n_splits=4).split(X, y, groups=groups):
                m = _lgb_reg(42, n=500).fit(X.iloc[trn], y[trn])
                res.append(y[te] - m.predict(X.iloc[te]))
            out[tgt] = float(np.std(np.concatenate(res)))
        nm = df.gap.to_numpy() > 0
        y = np.log1p(df.gap.to_numpy()[nm])
        res = []
        for trn, te in GroupKFold(n_splits=4).split(X[nm], y, groups=groups[nm]):
            m = _lgb_reg(42, n=500).fit(X[nm].iloc[trn], y[trn])
            res.append(y[te] - m.predict(X[nm].iloc[te]))
        out["log_gap"] = float(np.std(np.concatenate(res)))
        out["gap"] = float(df.gap[df.gap > 0].mean()) * out["log_gap"]
        return out

    def fit(self, df):
        X = self.fb.fit(df).transform(df)
        self.sigma = self._sigma(X, df)
        met = (df.gap > 0).to_numpy().astype(int)
        self.clf = [_lgb_clf(s).fit(X, met) for s in self.seeds]
        self.m_e = [_lgb_reg(s).fit(X, df.e_form.to_numpy()) for s in self.seeds]
        self.m_v = [_lgb_reg(s).fit(X, df.vbm.to_numpy()) for s in self.seeds]
        nmm = met == 1
        self.m_g = [
            _lgb_reg(s).fit(X[nmm], np.log1p(df.gap.to_numpy()[nmm])) for s in self.seeds
        ]
        return self

    def predict(self, df):
        X = self.fb.transform(df)
        p = np.mean([m.predict_proba(X)[:, 1] for m in self.clf], axis=0)
        e = np.mean([m.predict(X) for m in self.m_e], axis=0)
        v = np.mean([m.predict(X) for m in self.m_v], axis=0)
        g = np.expm1(np.mean([m.predict(X) for m in self.m_g], axis=0))
        g = np.clip(g, 0.05, None)

        rng = np.random.default_rng(self.rng_seed)
        n = len(e)
        z = rng.standard_normal((n, self.n_mc))
        ef = e[:, None] + self.sigma["e_form"] * z
        vb = v[:, None] + self.sigma["vbm"] * z
        gp = np.clip(g[:, None] + self.sigma["gap"] * z, 1e-6, None)

        def V_of(ee, gg, vv):
            return (
                C._sq(ee - C.E_FORM_MAX)
                + C._sq(C.GAP_LO - gg)
                + C._sq(gg - C.GAP_HI)
                + C._sq(C.VBM_MIN - vv)
                + C._sq(vv - gg - C.CBM_MAX)
            )

        V_met = V_of(ef, np.zeros_like(ef), vb)
        V_non = V_of(ef, gp, vb)
        return ((1 - p[:, None]) * V_met + p[:, None] * V_non).mean(axis=1)


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
def evaluate(models, df_fit, df_eval, tag=""):
    rows = []
    preds = {}
    for m in models:
        m.fit(df_fit)
        pr = m.predict(df_eval)
        preds[m.name] = pr
        r = C.eval_regression(df_eval["V"].to_numpy(), pr, m.name)
        rows.append(r)
    return C.report(rows), preds


def grouped_cv(model_factory, df, n_splits=4):
    """Grouped (A,B) CV on 02, refitting encoders per fold (leak-free)."""
    from sklearn.model_selection import GroupKFold

    oof = np.zeros(len(df))
    groups = df["pair"].to_numpy()
    for trn, te in GroupKFold(n_splits=n_splits).split(df, groups=groups):
        m = model_factory()
        m.fit(df.iloc[trn])
        oof[te] = m.predict(df.iloc[te])
    return oof


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", action="store_true", help="额外跑 02 内分组 CV")
    ap.add_argument("--n-splits", type=int, default=4)
    args = ap.parse_args()

    tr = C.load("train")
    va = C.load("val")
    ho = C.load("holdout")

    err = float(np.abs(C.compute_V(tr.e_form, tr.gap, tr.vbm, tr.cbm) - tr.V.to_numpy()).max())
    print(f"[自检] 四物理量重算 V 的最大偏差 = {err:.3e}   训练 {len(tr)} 验证 {len(va)} holdout {len(ho)}")

    factories = [
        ("DirectV", lambda: DirectV()),
        ("Terms", lambda: Terms()),
        ("DecompMC", lambda: DecompMC()),
    ]

    print("\n=== 验证集 03（567 个未见 (A,B) 对）===")
    models = [f() for _, f in factories]
    tbl, preds = evaluate(models, tr, va)
    print(tbl.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # simple equal-weight blend
    yva = va["V"].to_numpy()
    names = [m.name for m in models]
    blend = np.mean([preds[n] for n in names], axis=0)
    r = C.eval_regression(yva, blend, "Blend (3 等权)")
    print(C.report([r]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    if args.cv:
        print(f"\n=== 02 内分组 CV（{args.n_splits} 折，按 (A,B) 分组）===")
        rows = []
        for name, f in factories:
            oof = grouped_cv(f, tr, args.n_splits)
            rows.append(C.eval_regression(tr["V"].to_numpy(), oof, name))
            np.save(os.path.join(C.OUT_DIR, f"q1_oof_{name}.npy"), oof)
        print(C.report(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    os.makedirs(C.OUT_DIR, exist_ok=True)
    tbl.to_csv(os.path.join(C.OUT_DIR, "q1_val_report.csv"), index=False, encoding="utf-8-sig")
    print(f"\n[输出] {os.path.join(C.OUT_DIR, 'q1_val_report.csv')}")


if __name__ == "__main__":
    main()
