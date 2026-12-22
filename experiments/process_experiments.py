# -*- coding: utf-8 -*-
"""Paper process experiments E1-E3: folds, GBDT hyperparams, MC draws, seeds.

Discipline: train on 02 / validate on 03 only; 04 is never read.
Metrics are calibration + tail recall + sharpness on 03; output to output/paper_process/.
"""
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


def build_oof(df, K, unit, seed=42):
    """Return (out-of-fold train features, val features). unit = pair / row."""
    from sklearn.model_selection import GroupKFold, KFold

    if unit == "pair":
        splitter = GroupKFold(n_splits=K)
        splits = splitter.split(df, groups=df["pair"].to_numpy())
    else:
        splitter = KFold(n_splits=K, shuffle=True, random_state=seed)
        splits = splitter.split(df)

    parts = []
    for trn, te in splits:
        enc = C.fit_encoders(df.iloc[trn])
        Fte = C.build_features(df.iloc[te], enc, ELEM).reset_index(drop=True)
        Fte.index = df.index[te]
        parts.append(Fte)
    Xtr = pd.concat(parts).sort_index().reindex(df.index)

    enc_full = C.fit_encoders(df)
    Xva = C.build_features(va, enc_full, ELEM)
    return Xtr, Xva


def estimate_sigma(X, df):
    """Same convention as DecompMC._sigma: 4-fold residual std grouped by pair."""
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


def fit_clf(X, df, seeds):
    met = (df.gap > 0).to_numpy().astype(int)
    return [Q1._lgb_clf(s).fit(X, met) for s in seeds]


def fit_regs(X, df, trees, lr, leaves, seeds):
    met = (df.gap > 0).to_numpy().astype(int)
    nmm = met == 1
    m_e, m_v, m_g = [], [], []
    for s in seeds:
        m_e.append(Q1._lgb_reg(s, n=trees, leaves=leaves, lr=lr).fit(X, df.e_form.to_numpy()))
        m_v.append(Q1._lgb_reg(s, n=trees, leaves=leaves, lr=lr).fit(X, df.vbm.to_numpy()))
        m_g.append(Q1._lgb_reg(s, n=trees, leaves=leaves, lr=lr).fit(
            X[nmm], np.log1p(df.gap.to_numpy()[nmm])))
    return m_e, m_v, m_g


def predict_parts(clf, m_e, m_v, m_g, Xva, sigma):
    p = np.mean([m.predict_proba(Xva)[:, 1] for m in clf], axis=0)
    e = np.mean([m.predict(Xva) for m in m_e], axis=0)
    v = np.mean([m.predict(Xva) for m in m_v], axis=0)
    g = np.expm1(np.mean([m.predict(Xva) for m in m_g], axis=0))
    return {"p": p, "e": e, "v": v, "g": g, "sigma": sigma}


def eval_parts(parts, tag, n_mc=1500):
    pred = F.aggregate(parts, "mix", n_mc=n_mc, mc=True)
    r = F.eval_tail(y, pred, tag)
    r["p_AUC"] = float(__import__("sklearn.metrics", fromlist=["roc_auc_score"]).roc_auc_score(
        (va.gap > 0).to_numpy(), parts["p"]))
    return r


# Baseline sigma: fixed, so CV is not rerun per config and only hyperparams vary
Xtr0, Xva0 = build_oof(tr, 4, "pair")
SIGMA = estimate_sigma(Xtr0, tr)
print("[sigma]", {k: round(v, 4) for k, v in SIGMA.items()}, flush=True)

# ---------------------------------------------------------------------------
# E1 fold count and fold unit
# ---------------------------------------------------------------------------
print("\n=== E1 折数与折单位（GBDT 默认：1200/0.03/31；1 seed）===", flush=True)
rows = []
for unit in ("pair", "row"):
    for K in (2, 4, 8):
        Xtr, Xva = build_oof(tr, K, unit)
        clf = fit_clf(Xtr, tr, (42,))
        regs = fit_regs(Xtr, tr, 1200, 0.03, 31, (42,))
        parts = predict_parts(clf, *regs, Xva, SIGMA)
        r = eval_parts(parts, "K=%d %s" % (K, unit))
        r["fold_unit"] = unit
        r["K"] = K
        rows.append(r)
        print("%-12s R2=%.4f rho=%.4f R@20V2=%2d R@50V05=%2d min=%.4f"
              % (r["model"], r["R2"], r["spearman"], r["R@20_V2"], r["R@50_V05"], r["minVhat"]),
              flush=True)
e1 = pd.DataFrame(rows)
e1.to_csv(os.path.join(OUT, "e1_folds.csv"), index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------------------
# E2 GBDT hyperparam grid (1 seed; classifier fixed)
# ---------------------------------------------------------------------------
print("\n=== E2 GBDT 超参网格（fold=4 pair；1 seed）===", flush=True)
clf0 = fit_clf(Xtr0, tr, (42,))
rows = []
for trees in (600, 1200, 1800):
    for lr in (0.03, 0.05):
        for leaves in (15, 31, 63):
            regs = fit_regs(Xtr0, tr, trees, lr, leaves, (42,))
            parts = predict_parts(clf0, *regs, Xva0, SIGMA)
            r = eval_parts(parts, "t%d_lr%.2f_l%d" % (trees, lr, leaves))
            r.update({"trees": trees, "lr": lr, "leaves": leaves})
            rows.append(r)
            print("%-18s R2=%.4f rho=%.4f R@20V2=%2d R@50V05=%2d min=%.4f"
                  % (r["model"], r["R2"], r["spearman"], r["R@20_V2"], r["R@50_V05"], r["minVhat"]),
                  flush=True)
e2 = pd.DataFrame(rows)
e2 = e2.sort_values(["R@20_V2", "R@50_V05", "R2"], ascending=False).reset_index(drop=True)
e2.to_csv(os.path.join(OUT, "e2_hyperparam_grid.csv"), index=False, encoding="utf-8-sig")
print("\nTop 5 by tail recall:\n", e2.head(5)[
    ["model", "trees", "lr", "leaves", "R2", "spearman", "R@20_V2", "R@50_V05", "minVhat"]
].to_string(index=False), flush=True)

# ---------------------------------------------------------------------------
# E3 MC draw count and seed count (using best E2 config)
# ---------------------------------------------------------------------------
best = e2.iloc[0]
trees, lr, leaves = int(best["trees"]), float(best["lr"]), int(best["leaves"])
print("\n=== E3a MC 次数（best=%s；1 seed）===" % best["model"], flush=True)
regs = fit_regs(Xtr0, tr, trees, lr, leaves, (42,))
parts = predict_parts(clf0, *regs, Xva0, SIGMA)
rows = []
for n_mc in (300, 600, 1500, 3000, 6000):
    r = eval_parts(parts, "n_mc=%d" % n_mc, n_mc=n_mc)
    r["n_mc"] = n_mc
    rows.append(r)
    print("n_mc=%-5d R2=%.4f R@20V2=%2d R@50V05=%2d min=%.4f"
          % (n_mc, r["R2"], r["R@20_V2"], r["R@50_V05"], r["minVhat"]), flush=True)
e3a = pd.DataFrame(rows)
e3a.to_csv(os.path.join(OUT, "e3a_mc_draws.csv"), index=False, encoding="utf-8-sig")

print("\n=== E3b 种子数（best=%s；n_mc=1500）===" % best["model"], flush=True)
rows = []
for seeds in [(42,), (42, 7), (42, 7, 2026), (42, 7, 2026, 11, 13)]:
    clf_s = fit_clf(Xtr0, tr, seeds)
    regs_s = fit_regs(Xtr0, tr, trees, lr, leaves, seeds)
    parts = predict_parts(clf_s, *regs_s, Xva0, SIGMA)
    r = eval_parts(parts, "seeds=%d" % len(seeds))
    r["n_seeds"] = len(seeds)
    rows.append(r)
    print("seeds=%d R2=%.4f rho=%.4f R@20V2=%2d R@50V05=%2d min=%.4f"
          % (len(seeds), r["R2"], r["spearman"], r["R@20_V2"], r["R@50_V05"], r["minVhat"]),
          flush=True)
e3b = pd.DataFrame(rows)
e3b.to_csv(os.path.join(OUT, "e3b_seeds.csv"), index=False, encoding="utf-8-sig")

print("\n[done] ->", OUT)
