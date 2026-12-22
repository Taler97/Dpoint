# -*- coding: utf-8 -*-
r"""Q1F fork: fix the three tail-failure causes on a separate branch.

Internal design note; the only structural change is the aggregation layer:
mix (1-p)*V_metal + p*V_non, map (branch by p>=theta), tempK (sharpened blend).
Usage: python src/q1f.py [--quick] [--baseline].
"""

from __future__ import annotations

import argparse
import functools
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dpcommon as C
import q1 as Q1
from mf_features import MFAugmenter

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# 0 acceptance criteria: all must pass on 03, else treat as regression
# ---------------------------------------------------------------------------
CRIT = {
    "R@20_V2": (">=", 16.0, "尾部召回 R@20(V<2)，分母 41"),
    "R@50_V2": (">=", 29.0, "尾部召回 R@50(V<2)"),
    "R@20_V05": (">=", 10.0, "尾部召回 R@20(V<0.5)，分母 18"),
    "R@50_V05": (">=", 16.0, "尾部召回 R@50(V<0.5)"),
    "spearman": (">=", 0.944, "秩相关"),
    "R2": (">=", 0.840, "允许为尾部让 0.02"),
    "minVhat": ("<=", 0.30, "最锐的一行 V_hat"),
    "n_pred_lt05": (">=", 2.0, "预测 V_hat<0.5 行数；归零 = 聚合把锐度抹平（红灯）"),
}


# ---------------------------------------------------------------------------
# 1 tail evaluation (adds the fields missing from eval_regression)
# ---------------------------------------------------------------------------
def eval_tail(y_true, y_pred, name=""):
    """Calibration + top-k overlap + tail recall + sharpness; denominators dynamic."""
    from scipy.stats import spearmanr

    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    resid = y_true - y_pred
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    out = {
        "model": name,
        "n": len(y_true),
        "R2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        "RMSE": float(np.sqrt(ss_res / len(y_true))),
        "MAE": float(np.mean(np.abs(resid))),
        "bias": float(np.mean(resid)),
        "spearman": float(spearmanr(y_pred, y_true).statistic) if len(y_true) > 2 else float("nan"),
    }
    for k in (20, 50, 100, 200):
        if len(y_true) > k:
            out["top%d" % k] = len(set(np.argsort(y_true)[:k]) & set(np.argsort(y_pred)[:k]))

    o = np.argsort(y_pred)
    for thr, tag in ((2.0, "V2"), (0.5, "V05")):
        npos = int((y_true < thr).sum())
        out["n_pos_" + tag] = npos
        for k in (20, 50, 100):
            if len(y_true) > k and npos > 0:
                out["R@%d_%s" % (k, tag)] = int((y_true[o[:k]] < thr).sum())
    out["minVhat"] = float(np.min(y_pred))
    out["n_pred_lt2"] = int((y_pred < 2.0).sum())
    out["n_pred_lt05"] = int((y_pred < 0.5).sum())
    return out


TAIL_COLS = ["model", "n", "R2", "RMSE", "MAE", "bias", "spearman",
             "R@20_V2", "R@50_V2", "R@20_V05", "R@50_V05",
             "minVhat", "n_pred_lt2", "n_pred_lt05",
             "n_pos_V2", "n_pos_V05", "top20", "top50", "top100", "top200"]


def report_tail(rows):
    df = pd.DataFrame(rows)
    return df[[c for c in TAIL_COLS if c in df.columns]]


def judge(row):
    """Check all CRIT conditions; return (bool, detail)."""
    bad = []
    for key, (op, thr, _desc) in CRIT.items():
        v = row.get(key)
        if v is None or not np.isfinite(v):
            bad.append("%s=NA" % key)
            continue
        ok = (v >= thr) if op == ">=" else (v <= thr)
        if not ok:
            bad.append("%s=%.4f%s%.4f" % (key, v, op, thr))
    return (not bad), ("OK" if not bad else " | ".join(bad))


# ---------------------------------------------------------------------------
# 2 per-term V (problem formula, point estimate)
# ---------------------------------------------------------------------------
def V_pts(e, g, v):
    return (C._sq(np.asarray(e) - C.E_FORM_MAX)
            + C._sq(C.GAP_LO - np.asarray(g))
            + C._sq(np.asarray(g) - C.GAP_HI)
            + C._sq(C.VBM_MIN - np.asarray(v))
            + C._sq(np.asarray(v) - np.asarray(g) - C.CBM_MAX))


# ---------------------------------------------------------------------------
# 3 aggregation layer: the only structural change
# ---------------------------------------------------------------------------
def aggregate(parts, mode="mix", theta=0.7, gamma=None, n_mc=1500, mc_seed=1, mc=True):
    """Combine (p, e, v, g, sigma) into V_hat.

    mode: mix (E[V] blend), map (p>=theta picks branch), tempK (sharpened blend).
    mc: True averages noise within branch; False uses point estimates.
    """
    p = np.asarray(parts["p"], float)
    e = np.asarray(parts["e"], float)
    v = np.asarray(parts["v"], float)
    g = np.clip(np.asarray(parts["g"], float), 0.05, None)

    if mc:
        sig = parts["sigma"]
        rng = np.random.default_rng(mc_seed)
        n = len(e)
        z = rng.standard_normal((n, n_mc))
        ef = e[:, None] + sig["e_form"] * z
        vb = v[:, None] + sig["vbm"] * z
        gp = np.clip(g[:, None] + sig["gap"] * z, 1e-6, None)

        def V_of(ee, gg, vv):
            return (C._sq(ee - C.E_FORM_MAX) + C._sq(C.GAP_LO - gg) + C._sq(gg - C.GAP_HI)
                    + C._sq(C.VBM_MIN - vv) + C._sq(vv - gg - C.CBM_MAX))

        V_met = V_of(ef, np.zeros_like(ef), vb).mean(axis=1)
        V_non = V_of(ef, gp, vb).mean(axis=1)
    else:
        V_met = V_pts(e, np.zeros_like(e), v)
        V_non = V_pts(e, g, v)

    if mode == "mix":
        return (1 - p) * V_met + p * V_non
    if mode == "map":
        return np.where(p >= theta, V_non, V_met)
    if mode == "gate":
        # Two-tower agreement: open the gate if the gap head says "has gap",
        # even when the classifier is unsure. The gap head trains only on
        # nonmetal rows, so g >= gamma is independent evidence of a gap.
        open_ = (p >= theta) | (g >= float(gamma))
        return np.where(open_, V_non, V_met)
    if mode.startswith("temp"):
        k = float(mode[4:] or 8)
        q = p ** k / (p ** k + (1 - p) ** k + 1e-12)
        return (1 - q) * V_met + q * V_non
    raise ValueError("未知聚合方式 %r" % mode)


# ---------------------------------------------------------------------------
# 4 backbone A: pure GBDT (same features/config/sigma as q1.DecompMC)
# ---------------------------------------------------------------------------
ENC_PAT = ("_mean", "_std", "nonmet_rate", "gap_pos_mean", "_n_site")


class StaticFeatures:
    """Static descriptors only; drop the element target-encoding columns.

    Target encoding injects each element's average label onto unseen (A,B)
    pairs (all B=Ta inherit "metal"), hurting transfer; static-only fixes it.
    """

    def __init__(self):
        self.base = Q1.Features()

    def fit(self, df):
        self.base.fit(df)
        return self

    def transform(self, df):
        Z = self.base.transform(df)
        keep = [c for c in Z.columns if not any(p in c for p in ENC_PAT)]
        return Z[keep]


class OOFFeatures:
    """Use (A,B)-grouped out-of-fold stats for training-row target encoding.

    In-sample encoding leaks each row's own label (train AUC 1.0, 03 AUC 0.915);
    OOF keeps the information without leakage (03 AUC 0.9655).
    """

    def __init__(self, n_splits=4):
        self.n_splits = n_splits
        self.enc = None
        self.elem = C.element_table()
        self.oof = None

    def fit(self, df):
        self.enc = C.fit_encoders(df)
        self.oof = self._build_oof(df)
        return self

    def _build_oof(self, df):
        from sklearn.model_selection import GroupKFold

        groups = df["pair"].to_numpy()
        parts = []
        for trn, te in GroupKFold(n_splits=self.n_splits).split(df, groups=groups):
            enc = C.fit_encoders(df.iloc[trn])
            F_te = C.build_features(df.iloc[te], enc, self.elem).reset_index(drop=True)
            F_te.index = df.index[te]
            parts.append(F_te)
        return pd.concat(parts).sort_index()

    def transform(self, df, train=False):
        if train:
            return self.oof
        return C.build_features(df, self.enc, self.elem)


class GBDT:
    name = "GBDT"

    def __init__(self, seeds=Q1.SEEDS, n_mc=1500, features="full"):
        """features: full (in-sample encoding, leaks), static (descriptors only),
        oof (out-of-fold encoding, recommended), hybrid (static classifier + full heads).
        """
        self.seeds, self.n_mc = seeds, n_mc
        self.features = features
        if features == "static":
            self.fb = StaticFeatures()
        elif features == "oof":
            self.fb = OOFFeatures()
        else:
            self.fb = Q1.Features()
        self._keep = None

    def _split(self, X):
        """In hybrid mode, slice the static subset for the classifier."""
        if self.features != "hybrid":
            return X, X
        if self._keep is None:
            self._keep = [c for c in X.columns if not any(p in c for p in ENC_PAT)]
        return X, X[self._keep]

    def _sigma(self, X, df):
        from sklearn.model_selection import GroupKFold

        out = {}
        groups = df["pair"].to_numpy()
        for tgt in ("e_form", "vbm"):
            y = df[tgt].to_numpy()
            res = []
            for trn, te in GroupKFold(n_splits=4).split(X, y, groups=groups):
                m = Q1._lgb_reg(42, n=500).fit(X.iloc[trn], y[trn])
                res.append(y[te] - m.predict(X.iloc[te]))
            out[tgt] = float(np.std(np.concatenate(res)))
        nm = df.gap.to_numpy() > 0
        y = np.log1p(df.gap.to_numpy()[nm])
        res = []
        for trn, te in GroupKFold(n_splits=4).split(X[nm], y, groups=groups[nm]):
            m = Q1._lgb_reg(42, n=500).fit(X[nm].iloc[trn], y[trn])
            res.append(y[te] - m.predict(X[nm].iloc[te]))
        out["log_gap"] = float(np.std(np.concatenate(res)))
        out["gap"] = float(df.gap[df.gap > 0].mean()) * out["log_gap"]
        return out

    def _tr(self, df, train):
        return self.fb.transform(df, train=train) if self.features == "oof" \
            else self.fb.transform(df)

    def fit(self, df):
        self.fb.fit(df)
        X = self._tr(df, True)
        Xr, Xc = self._split(X)
        self.sigma = self._sigma(X, df)
        met = (df.gap > 0).to_numpy().astype(int)
        self.clf = [Q1._lgb_clf(s).fit(Xc, met) for s in self.seeds]
        self.m_e = [Q1._lgb_reg(s).fit(X, df.e_form.to_numpy()) for s in self.seeds]
        self.m_v = [Q1._lgb_reg(s).fit(X, df.vbm.to_numpy()) for s in self.seeds]
        nmm = met == 1
        self.m_g = [Q1._lgb_reg(s).fit(X[nmm], np.log1p(df.gap.to_numpy()[nmm]))
                    for s in self.seeds]
        return self

    def parts(self, df):
        X = self._tr(df, False)
        _, Xc = self._split(X)
        return {
            "p": np.mean([m.predict_proba(Xc)[:, 1] for m in self.clf], axis=0),
            "e": np.mean([m.predict(X) for m in self.m_e], axis=0),
            "v": np.mean([m.predict(X) for m in self.m_v], axis=0),
            "g": np.expm1(np.mean([m.predict(X) for m in self.m_g], axis=0)),
            "sigma": self.sigma,
        }


# ---------------------------------------------------------------------------
# 5 backbone B: MF prior + GBDT (same MF caching as q1_v3.StackedDecompMC)
# ---------------------------------------------------------------------------
class StackedFeatures:
    """Base + matrix-completion features; MF cached globally by (k, lam, fingerprint)."""

    _CACHE = {}

    def __init__(self, k=6, lam=1.0, static=False):
        self.k, self.lam = k, lam
        self.base = StaticFeatures() if static else Q1.Features()
        self.key = None

    @staticmethod
    def _fingerprint(df):
        return (int(df["id"].astype(np.int64).sum()), int(len(df)))

    def _mf(self, df):
        if self.key is None:
            self.key = (self.k, self.lam, *self._fingerprint(df))
        if self.key not in StackedFeatures._CACHE:
            StackedFeatures._CACHE[self.key] = MFAugmenter(k=self.k, lam=self.lam,
                                                           iters=40, n_folds=4)
        return StackedFeatures._CACHE[self.key]

    def fit(self, df):
        self.base.fit(df)
        aug = self._mf(df)
        if not hasattr(aug, "full_mat"):
            aug.fit(df)
        return self

    def transform(self, df, train=False):
        F = self.base.transform(df).reset_index(drop=True)
        M = self._mf(df).transform(df, use_oof=train).reset_index(drop=True)
        return pd.concat([F, M], axis=1)


class Stacked:
    name = "Stacked"

    def __init__(self, k=3, lam=1.0, seeds=Q1.SEEDS, n_mc=1500, features="full"):
        self.k, self.lam, self.seeds, self.n_mc = k, lam, seeds, n_mc
        self.features = features
        self.fb = StackedFeatures(k, lam, static=(features == "static"))

    def fit(self, df):
        from sklearn.model_selection import GroupKFold

        X = self.fb.fit(df).transform(df, train=True)
        met = (df.gap > 0).to_numpy().astype(int)
        self.clf = [Q1._lgb_clf(s).fit(X, met) for s in self.seeds]
        self.m_e = [Q1._lgb_reg(s).fit(X, df.e_form.to_numpy()) for s in self.seeds]
        self.m_v = [Q1._lgb_reg(s).fit(X, df.vbm.to_numpy()) for s in self.seeds]
        nmm = met == 1
        self.m_g = [Q1._lgb_reg(s).fit(X[nmm], np.log1p(df.gap.to_numpy()[nmm]))
                    for s in self.seeds]

        self.sigma = {}
        groups = df["pair"].to_numpy()
        for tgt in ("e_form", "vbm"):
            y = df[tgt].to_numpy()
            res = []
            for trn, te in GroupKFold(n_splits=4).split(X, y, groups=groups):
                m = Q1._lgb_reg(42, n=500).fit(X.iloc[trn], y[trn])
                res.append(y[te] - m.predict(X.iloc[te]))
            self.sigma[tgt] = float(np.std(np.concatenate(res)))
        y = np.log1p(df.gap.to_numpy()[nmm])
        res = []
        for trn, te in GroupKFold(n_splits=4).split(X[nmm], y, groups=groups[nmm]):
            m = Q1._lgb_reg(42, n=500).fit(X[nmm].iloc[trn], y[trn])
            res.append(y[te] - m.predict(X[nmm].iloc[te]))
        self.sigma["log_gap"] = float(np.std(np.concatenate(res)))
        self.sigma["gap"] = float(df.gap[df.gap > 0].mean()) * self.sigma["log_gap"]
        return self

    def parts(self, df):
        X = self.fb.transform(df, train=False)
        return {
            "p": np.mean([m.predict_proba(X)[:, 1] for m in self.clf], axis=0),
            "e": np.mean([m.predict(X) for m in self.m_e], axis=0),
            "v": np.mean([m.predict(X) for m in self.m_v], axis=0),
            "g": np.expm1(np.mean([m.predict(X) for m in self.m_g], axis=0)),
            "sigma": self.sigma,
        }

# ---------------------------------------------------------------------------
# 6 regression check: recompute baseline table from saved npy (no training)
# ---------------------------------------------------------------------------
DISK = [
    ("q1_v3_val_DecompMC.npy", "DecompMC"),
    ("q1_v3_val_Stacked-DecompMC.npy", "Stacked-DecompMC"),
    ("q1_v3_val_Stacked-Terms.npy", "Stacked-Terms"),
    ("q1_v3_val_Terms.npy", "Terms"),
    ("q1_val_blend.npy", "最终等权融合（交付版）"),
]


def baseline_from_disk(va):
    y = va.V.to_numpy()
    rows = []
    for f, name in DISK:
        path = os.path.join(C.OUT_DIR, f)
        if not os.path.exists(path):
            continue
        rows.append(eval_tail(y, np.load(path), name))
    return report_tail(rows)


# ---------------------------------------------------------------------------
# 7 main: aggregation grid on 03 (selection uses only this table)
# ---------------------------------------------------------------------------
MODE_GRID = [("mix", 0.0), ("map", 0.3), ("map", 0.5), ("map", 0.7), ("map", 0.9),
             ("temp4", 0.0), ("temp8", 0.0)]


def _quick_reg(seed=42, n=600, leaves=31, lr=0.04):
    from lightgbm import LGBMRegressor
    return LGBMRegressor(n_estimators=600, learning_rate=lr, num_leaves=leaves,
                         min_child_samples=20, subsample=0.9, subsample_freq=1,
                         colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, verbose=-1)


def _quick_clf(seed=42):
    from lightgbm import LGBMClassifier
    return LGBMClassifier(n_estimators=600, learning_rate=0.04, num_leaves=31,
                          min_child_samples=30, subsample=0.9, subsample_freq=1,
                          colsample_bytree=0.8, reg_lambda=1.0, random_state=seed,
                          verbose=-1, is_unbalance=True)


def tag_of(backbone, k, mode, theta):
    kk = ("(k=%d)" % k) if k else ""
    if mode == "map":
        return "%s%s  MAP theta=%.1f" % (backbone, kk, theta)
    if mode == "mix":
        return "%s%s  E[V] 混合（现状）" % (backbone, kk)
    return "%s%s  %s 锐化" % (backbone, kk, mode)


def grouped_cv_parts(backbone, df, n_splits=4, n_mc=1500):
    """OOF parts from (A,B)-grouped CV on 02 (second evidence line)."""
    from sklearn.model_selection import GroupKFold

    groups = df["pair"].to_numpy()
    n = len(df)
    out = {"p": np.zeros(n), "e": np.zeros(n), "v": np.zeros(n), "g": np.zeros(n)}
    sigs = []
    for i, (trn, te) in enumerate(GroupKFold(n_splits=n_splits).split(df, groups=groups)):
        m = backbone()
        m.fit(df.iloc[trn])
        pt = m.parts(df.iloc[te])
        for key in out:
            out[key][te] = pt[key]
        sigs.append(pt["sigma"])
        print("     折 %d/%d 完成（train %d / test %d）"
              % (i + 1, n_splits, len(trn), len(te)), flush=True)
    out["sigma"] = {k: float(np.mean([s[k] for s in sigs])) for k in sigs[0]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", action="store_true", help="额外跑 02 内分组 CV（第二条证据线）")
    ap.add_argument("--cv-only", action="store_true", help="只跑 02 内分组 CV，跳过 03 网格")
    ap.add_argument("--cv-backbone", default="gbdt", choices=["gbdt", "stacked"])
    ap.add_argument("--cv-k", type=int, default=3)
    ap.add_argument("--cv-splits", type=int, default=4)
    ap.add_argument("--features", default="full", choices=["full", "static", "oof"],
                    help="full=原口径; static=去掉目标编码; oof=目标编码改折外(泄漏修复)")
    ap.add_argument("--quick", action="store_true", help="1 seed / 600 棵 / n_mc=600（探索用）")
    ap.add_argument("--baseline", action="store_true", help="只复算落盘基线，不训练")
    ap.add_argument("--ks", default="3,6", help="Stacked 的 k 列表")
    ap.add_argument("--no-stacked", action="store_true", help="只跑 GBDT 主干")
    ap.add_argument("--only", default="", help="只跑指定模式，如 map,temp4")
    ap.add_argument("--no-mc", action="store_true", help="聚合用点估计（更快，与生产有差）")
    ap.add_argument("--tag", default="", help="输出文件名后缀，避免不同批次互相覆盖")
    ap.add_argument("--dump-parts", default="", help="把各主干的 (p,e,v,g,sigma) 存 npz，后续扫参数免重训")
    ap.add_argument("--from-parts", default="", help="从 npz 载入 parts 重扫聚合，不训练")
    args = ap.parse_args()

    tr = C.load("train")
    va = C.load("val")
    y = va.V.to_numpy()
    print("训练 02 = %d 行 / 验证 03 = %d 行；03 尾部：V<2 有 %d 条，V<0.5 有 %d 条"
          % (len(tr), len(va), int((y < 2).sum()), int((y < 0.5).sum())))

    print("\n=== [0] 落盘基线复算（方案 §2.1 + 尾部指标；不训练）===")
    base = baseline_from_disk(va)
    print(base.to_string(index=False, float_format=lambda v: "%.4f" % v))
    print("[工件漂移] 上述 q1_v3_val_*.npy 生成于 2026-11-26 23:12，早于 a29244a（03:56 加"
          "氧化态/电子结构特征）与 ac97acc（11:08 修 V_hat<0），故**成员列是旧代码的工件**。"
          "当前代码的现状请用 probe/q1f_blend_recheck.py（它逐位复现 q1_val_blend.npy，max|diff|=0）",
          end="")
    print("：病灶 A 在当前代码下依然成立，且比方案表格更明显。")

    if args.baseline:
        return 0

    n_mc = 600 if args.quick else 1500
    if args.quick:
        Q1.SEEDS = (42,)
        Q1._lgb_reg = _quick_reg
        Q1._lgb_clf = _quick_clf
        print("\n[quick] 1 seed / 600 棵 / n_mc=600 —— 只做横向比较，不与生产表混读")

    ks = [int(s) for s in args.ks.split(",") if s.strip()]

    if args.from_parts:
        # no retrain: load saved parts and sweep aggregation params
        rows, parts_by_bb = [], {}
        for f in sorted(os.listdir(args.from_parts)):
            if not f.endswith(".npz"):
                continue
            z = np.load(os.path.join(args.from_parts, f))
            parts = {"p": z["p"], "e": z["e"], "v": z["v"], "g": z["g"],
                     "sigma": {"e_form": float(z["sig_e"]), "vbm": float(z["sig_v"]),
                               "gap": float(z["sig_g"]), "log_gap": float(z["sig_lg"])}}
            name, k = f[:-4].split("__")
            k = int(k) if k != "0" else None
            parts_by_bb[(name, k)] = parts
        print("\n[from-parts] 载入 %d 个主干的 parts（不训练）" % len(parts_by_bb))
        for (name, k), parts in parts_by_bb.items():
            for mode, theta in MODE_GRID:
                if args.only and mode not in args.only.split(","):
                    continue
                for mcf in ((True,) if args.no_mc else (True, False)):
                    pr = aggregate(parts, mode, theta, n_mc=n_mc, mc=mcf)
                    tag = tag_of(name, k, mode, theta) + ("" if mcf else "  [点估计]")
                    r = eval_tail(y, pr, tag)
                    ok, why = judge(r)
                    r["pass_crit"], r["note"] = ok, why
                    rows.append(r)
        tbl = pd.DataFrame(rows)
        cols = ["model", "R2", "spearman", "R@20_V2", "R@50_V2", "R@20_V05", "R@50_V05",
                "minVhat", "n_pred_lt2", "n_pred_lt05", "pass_crit", "note"]
        print("\n=== [from-parts] 03 聚合网格 ===")
        print(tbl[cols].sort_values(["pass_crit", "R@50_V05", "R@20_V2"], ascending=False)
              .to_string(index=False, float_format=lambda v: "%.4f" % v if isinstance(v, float) else str(v)))
        out = os.path.join(C.OUT_DIR, "q1f_03_compare%s.csv" % args.tag)
        report_tail(rows).assign(pass_crit=tbl.pass_crit, note=tbl.note).to_csv(
            out, index=False, encoding="utf-8-sig")
        print("[输出] %s" % out)
        return 0

    tag_ft = "" if args.features == "full" else "Static"
    backbones = [] if args.cv_only else [("GBDT", None, GBDT(n_mc=n_mc, features=args.features))]
    if not args.cv_only and not args.no_stacked and args.features != "oof":
        backbones += [("Stacked", k, Stacked(k=k, n_mc=n_mc, features=args.features)) for k in ks]

    rows, parts_by_bb = [], {}
    for name, k, model in backbones:
        print("\n[拟合] %s%s ..." % (name, ("(k=%d)" % k) if k else ""), flush=True)
        model.fit(tr)
        parts = model.parts(va)
        parts_by_bb[(name, k)] = parts
        if args.dump_parts:
            os.makedirs(args.dump_parts, exist_ok=True)
            np.savez(os.path.join(args.dump_parts, "%s__%d.npz" % (name, k or 0)),
                     p=parts["p"], e=parts["e"], v=parts["v"], g=parts["g"],
                     sig_e=parts["sigma"]["e_form"], sig_v=parts["sigma"]["vbm"],
                     sig_g=parts["sigma"]["gap"], sig_lg=parts["sigma"]["log_gap"])
        print("     03 上 p：min %.4f / 中位 %.4f / max %.4f；金属支硬下界 min (1-p)*7.84 = %.4f"
              % (parts["p"].min(), np.median(parts["p"]), parts["p"].max(),
                 float(np.min((1 - parts["p"]) * 7.84))), flush=True)
        for mode, theta in MODE_GRID:
            if args.only and mode not in args.only.split(","):
                continue
            pr = aggregate(parts, mode, theta, n_mc=n_mc, mc=not args.no_mc)
            if False:  # saved artifacts are from old code; bitwise check only for full mode
                pass
            if mode == "mix" and not args.quick and not args.no_mc and args.features == "full":
                ref_name = {("GBDT", None): "q1_v3_val_DecompMC.npy",
                            ("Stacked", 3): "q1_v3_val_Stacked-DecompMC.npy"}.get((name, k))
                if ref_name and os.path.exists(os.path.join(C.OUT_DIR, ref_name)):
                    ref = np.load(os.path.join(C.OUT_DIR, ref_name))
                    print("     [逐位核对] %s 的 mix 聚合 vs 落盘 %s：max|diff| = %.3e"
                          % (name, ref_name, float(np.max(np.abs(pr - ref)))))
            r = eval_tail(y, pr, tag_of(name, k, mode, theta))
            ok, why = judge(r)
            r["pass_crit"], r["note"] = ok, why
            rows.append(r)

    if rows:
        tbl = pd.DataFrame(rows)
        cols = ["model", "R2", "spearman", "R@20_V2", "R@50_V2", "R@20_V05", "R@50_V05",
                "minVhat", "n_pred_lt2", "n_pred_lt05", "pass_crit", "note"]
        print("\n=== [1] 03 聚合网格（02 训练；选型只看这张表）===")
        print(tbl[cols].to_string(index=False,
              float_format=lambda v: "%.4f" % v if isinstance(v, float) else str(v)))
        print("\n满足 §3 全部判据的配置：%d / %d" % (int(tbl.pass_crit.sum()), len(tbl)))

        out = os.path.join(C.OUT_DIR, "q1f_03_compare%s.csv" % args.tag)
        report_tail(rows).assign(pass_crit=tbl.pass_crit, note=tbl.note).to_csv(
            out, index=False, encoding="utf-8-sig")
        print("[输出] %s" % out)

    # MAP pins many rows to the metal-branch lower bound; downstream QUBO
    # normalizes by min/max.
    if args.cv:
        print("\n=== [2] 02 内分组 CV（%d 折，按 (A,B) 分组；主干 %s）==="
              % (args.cv_splits, args.cv_backbone), flush=True)
        mk = (lambda: GBDT(n_mc=n_mc, features=args.features)) \
            if args.cv_backbone == "gbdt" else \
            (lambda: Stacked(k=args.cv_k, n_mc=n_mc, features=args.features))
        oof = grouped_cv_parts(mk, tr, args.cv_splits, n_mc)
        ytr = tr.V.to_numpy()
        rows_cv = []
        for mode, theta in MODE_GRID:
            if args.only and mode not in args.only.split(","):
                continue
            pr = aggregate(oof, mode, theta, n_mc=n_mc, mc=not args.no_mc)
            rows_cv.append(eval_tail(ytr, pr, "CV-" + tag_of(args.cv_backbone, None, mode, theta)))
        cv_tbl = pd.DataFrame(rows_cv)
        print(cv_tbl[["model", "R2", "spearman", "R@20_V2", "R@50_V2", "R@20_V05",
                      "R@50_V05", "minVhat", "n_pred_lt05"]].to_string(
            index=False, float_format=lambda v: "%.4f" % v if isinstance(v, float) else str(v)))
        p_cv = os.path.join(C.OUT_DIR, "q1f_02cv_compare%s.csv" % args.tag)
        report_tail(rows_cv).to_csv(p_cv, index=False, encoding="utf-8-sig")
        print("[输出] %s" % p_cv)

    if not parts_by_bb:
        return 0
    print("\n[并列检查] MAP 下 V_hat 的重复度（下游 QUBO 归一化依赖 min/max）：")
    for (name, k), parts in parts_by_bb.items():
        pr = aggregate(parts, "map", 0.7, n_mc=n_mc, mc=not args.no_mc)
        vals, cnt = np.unique(np.round(pr, 6), return_counts=True)
        top = np.argsort(-cnt)[:3]
        print("  %-14s 唯一取值 %4d 个；最密集 %s"
              % (tag_of(name, k, "map", 0.7).split("  ")[0], len(vals),
                 "，".join("%.4f x %d 行" % (vals[i], cnt[i]) for i in top)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
