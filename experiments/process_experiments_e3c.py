# -*- coding: utf-8 -*-
"""E3c: recheck MC draw count and seed count on final config 1200/0.03/31 (uses 02/03 only)."""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import dpcommon as C  # noqa: E402
import q1 as Q1  # noqa: E402
import q1f as F  # noqa: E402

warnings.filterwarnings("ignore")
OUT = os.path.join(ROOT, "output", "paper_process")

tr = C.load("train")
va = C.load("val")
y = va.V.to_numpy()
ELEM = C.element_table()


def build_oof(df, K=4):
    from sklearn.model_selection import GroupKFold
    parts = []
    for trn, te in GroupKFold(n_splits=K).split(df, groups=df["pair"].to_numpy()):
        enc = C.fit_encoders(df.iloc[trn])
        Fte = C.build_features(df.iloc[te], enc, ELEM).reset_index(drop=True)
        Fte.index = df.index[te]
        parts.append(Fte)
    return (pd.concat(parts).sort_index().reindex(df.index),
            C.build_features(va, C.fit_encoders(df), ELEM))


def estimate_sigma(X, df):
    from sklearn.model_selection import GroupKFold
    groups = df["pair"].to_numpy()
    out = {}
    for tgt in ("e_form", "vbm"):
        yy = df[tgt].to_numpy()
        res = []
        for trn, te in GroupKFold(n_splits=4).split(X, yy, groups=groups):
            m = Q1._lgb_reg(42, n=500).fit(X.iloc[trn], yy[trn])
            res.append(yy[te] - m.predict(X.iloc[te]))
        out[tgt] = float(np.std(np.concatenate(res)))
    nm = df.gap.to_numpy() > 0
    yy = np.log1p(df.gap.to_numpy()[nm])
    res = []
    for trn, te in GroupKFold(n_splits=4).split(X[nm], yy, groups=groups[nm]):
        m = Q1._lgb_reg(42, n=500).fit(X[nm].iloc[trn], yy[trn])
        res.append(yy[te] - m.predict(X[nm].iloc[te]))
    out["log_gap"] = float(np.std(np.concatenate(res)))
    out["gap"] = float(df.gap[df.gap > 0].mean()) * out["log_gap"]
    return out


Xtr, Xva = build_oof(tr)
SIGMA = estimate_sigma(Xtr, tr)
met = (tr.gap > 0).to_numpy().astype(int)
nmm = met == 1
TREES, LR, LEAVES = 1200, 0.03, 31


def fit_parts(seeds):
    clf = [Q1._lgb_clf(s).fit(Xtr, met) for s in seeds]
    m_e = [Q1._lgb_reg(s, n=TREES, leaves=LEAVES, lr=LR).fit(Xtr, tr.e_form.to_numpy()) for s in seeds]
    m_v = [Q1._lgb_reg(s, n=TREES, leaves=LEAVES, lr=LR).fit(Xtr, tr.vbm.to_numpy()) for s in seeds]
    m_g = [Q1._lgb_reg(s, n=TREES, leaves=LEAVES, lr=LR).fit(
        Xtr[nmm], np.log1p(tr.gap.to_numpy()[nmm])) for s in seeds]
    return {
        "p": np.mean([m.predict_proba(Xva)[:, 1] for m in clf], axis=0),
        "e": np.mean([m.predict(Xva) for m in m_e], axis=0),
        "v": np.mean([m.predict(Xva) for m in m_v], axis=0),
        "g": np.expm1(np.mean([m.predict(Xva) for m in m_g], axis=0)),
        "sigma": SIGMA,
    }


rows = []
parts1 = fit_parts((42,))
for n_mc in (300, 600, 1500, 3000, 6000):
    pred = F.aggregate(parts1, "mix", n_mc=n_mc, mc=True)
    r = F.eval_tail(y, pred, "n_mc=%d" % n_mc)
    r["n_mc"] = n_mc
    rows.append(r)
    print("n_mc=%-5d R2=%.4f R@20V2=%2d R@50V05=%2d min=%.4f"
          % (n_mc, r["R2"], r["R@20_V2"], r["R@50_V05"], r["minVhat"]), flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "e3c_mc_draws.csv"), index=False, encoding="utf-8-sig")

rows = []
for seeds in [(42,), (42, 7), (42, 7, 2026), (42, 7, 2026, 11, 13)]:
    pred = F.aggregate(fit_parts(seeds), "mix", n_mc=1500, mc=True)
    r = F.eval_tail(y, pred, "seeds=%d" % len(seeds))
    r["n_seeds"] = len(seeds)
    rows.append(r)
    print("seeds=%d R2=%.4f rho=%.4f R@20V2=%2d R@50V05=%2d min=%.4f"
          % (len(seeds), r["R2"], r["spearman"], r["R@20_V2"], r["R@50_V05"], r["minVhat"]),
          flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "e3c_seeds.csv"), index=False, encoding="utf-8-sig")
print("[done]")
