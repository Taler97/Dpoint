# -*- coding: utf-8 -*-
"""E0: 3-seed comparison of DirectV / Terms / DecompMC on the same out-of-fold features (uses 02/03)."""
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
os.makedirs(OUT, exist_ok=True)

tr = C.load("train")
va = C.load("val")
y = va.V.to_numpy()
ELEM = C.element_table()
SEEDS = (42, 7, 2026)


def build_oof(df, K=4):
    from sklearn.model_selection import GroupKFold
    parts = []
    for trn, te in GroupKFold(n_splits=K).split(df, groups=df["pair"].to_numpy()):
        enc = C.fit_encoders(df.iloc[trn])
        Fte = C.build_features(df.iloc[te], enc, ELEM).reset_index(drop=True)
        Fte.index = df.index[te]
        parts.append(Fte)
    Xtr = pd.concat(parts).sort_index().reindex(df.index)
    Xva = C.build_features(va, C.fit_encoders(df), ELEM)
    return Xtr, Xva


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


Xtr, Xva = build_oof(tr, 4)
SIGMA = estimate_sigma(Xtr, tr)
rows = []

# DirectV
pred_d = np.mean([Q1._lgb_reg(s).fit(Xtr, tr.V.to_numpy()).predict(Xva) for s in SEEDS], axis=0)
rows.append(F.eval_tail(y, pred_d, "DirectV"))

# Terms
terms_pred = {}
for t in Q1.TERMS:
    terms_pred[t] = np.mean(
        [Q1._lgb_reg(s).fit(Xtr, tr[t].to_numpy()).predict(Xva) for s in SEEDS], axis=0)
pred_t = np.sum([np.maximum(0.0, terms_pred[t]) for t in Q1.TERMS], axis=0)
rows.append(F.eval_tail(y, pred_t, "Terms"))

# DecompMC
met = (tr.gap > 0).to_numpy().astype(int)
nmm = met == 1
clf = [Q1._lgb_clf(s).fit(Xtr, met) for s in SEEDS]
m_e = [Q1._lgb_reg(s).fit(Xtr, tr.e_form.to_numpy()) for s in SEEDS]
m_v = [Q1._lgb_reg(s).fit(Xtr, tr.vbm.to_numpy()) for s in SEEDS]
m_g = [Q1._lgb_reg(s).fit(Xtr[nmm], np.log1p(tr.gap.to_numpy()[nmm])) for s in SEEDS]
parts = {
    "p": np.mean([m.predict_proba(Xva)[:, 1] for m in clf], axis=0),
    "e": np.mean([m.predict(Xva) for m in m_e], axis=0),
    "v": np.mean([m.predict(Xva) for m in m_v], axis=0),
    "g": np.expm1(np.mean([m.predict(Xva) for m in m_g], axis=0)),
    "sigma": SIGMA,
}
pred_dm = F.aggregate(parts, "mix", n_mc=1500, mc=True)
rows.append(F.eval_tail(y, pred_dm, "DecompMC"))

d = pd.DataFrame(rows)
d.to_csv(os.path.join(OUT, "e0_models_3seed.csv"), index=False, encoding="utf-8-sig")
print(d[["model", "R2", "RMSE", "MAE", "spearman", "R@20_V2", "R@50_V05",
         "minVhat", "top20", "top50", "top100"]].to_string(
    index=False, float_format=lambda v: "%.4f" % v))
print("[done] ->", os.path.join(OUT, "e0_models_3seed.csv"))
