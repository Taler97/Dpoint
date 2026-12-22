# -*- coding: utf-8 -*-
"""Full-pipeline check: drop the 52-d element-level target encoding and compare 03 metrics.

Runs the whole chain (classifier + e/v/g heads + sigma + aggregation) on 03.
"""
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import dpcommon as C  # noqa: E402
import q1 as Q1  # noqa: E402
import q1f as F  # noqa: E402

ENC_PAT = ("_mean", "_std", "nonmet_rate", "gap_pos_mean", "_n_site")


class StaticFB:
    """Static descriptors only (periodic table / electronic / tolerance / oxidation), no element-level target encoding."""

    def __init__(self):
        self.base = Q1.Features()

    def fit(self, df):
        self.base.fit(df)
        return self

    def transform(self, df):
        Z = self.base.transform(df)
        keep = [c for c in Z.columns if not any(p in c for p in ENC_PAT)]
        return Z[keep]


class GBDTStatic(F.GBDT):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.fb = StaticFB()


tr, va, ho = C.load("train"), C.load("val"), C.load("holdout")
y = va.V.to_numpy()

print("[拟合] GBDT（静态特征版，02 训练，3 seeds × 1200 棵）...", flush=True)
m = GBDTStatic(n_mc=1500).fit(tr)
Pva, Pho = m.parts(va), m.parts(ho)
print("  特征维度 = %d" % m.fb.transform(va).shape[1])
print("  03 上 p：min %.4f / 中位 %.4f / max %.4f；金属支硬下界 min (1-p)*7.84 = %.4f"
      % (Pva["p"].min(), np.median(Pva["p"]), Pva["p"].max(),
         float(np.min((1 - Pva["p"]) * 7.84))))

rows = []
for mode, th in (("mix", 0.0), ("map", 0.5), ("map", 0.7), ("map", 0.9)):
    pr = F.aggregate(Pva, mode, th)
    tag = "静态特征 " + ("mix（E[V]）" if mode == "mix" else "MAP θ=%.1f" % th)
    r = F.eval_tail(y, pr, tag)
    ok, why = F.judge(r)
    r["pass_crit"], r["note"] = ok, why
    rows.append(r)
d = pd.DataFrame(rows)
print("\n=== 03（02 训练）===")
print(d[["model", "R2", "spearman", "R@20_V2", "R@50_V2", "R@20_V05", "R@50_V05",
         "minVhat", "n_pred_lt05", "pass_crit", "note"]].to_string(index=False))

print("\n=== 对照（现状特征）===")
print("  GBDT mix : R2 0.8498 rho 0.9499 R@20_V2 16 R@20_V05 11 minVhat 0.2267 pred<0.5 6")
print("  GBDT MAP0.7: R2 0.8459 rho 0.9475 R@20_V2 17 R@20_V05 12 minVhat 0.2250 pred<0.5 6")

np.savez(os.path.join(ROOT, "output", "q1f_parts", "Static_GBDT__0.npz"),
         p=Pva["p"], e=Pva["e"], v=Pva["v"], g=Pva["g"],
         sig_e=Pva["sigma"]["e_form"], sig_v=Pva["sigma"]["vbm"],
         sig_g=Pva["sigma"]["gap"], sig_lg=Pva["sigma"]["log_gap"])
np.savez(os.path.join(ROOT, "output", "q1f_parts", "StaticHoldout_GBDT__0.npz"),
         p=Pho["p"], e=Pho["e"], v=Pho["v"], g=Pho["g"],
         sig_e=Pho["sigma"]["e_form"], sig_v=Pho["sigma"]["vbm"],
         sig_g=Pho["sigma"]["gap"], sig_lg=Pho["sigma"]["log_gap"])
d.to_csv(os.path.join(ROOT, "output", "q1f_static_03.csv"), index=False, encoding="utf-8-sig")
