# -*- coding: utf-8 -*-
"""After the OOF fix: is the equal-weight blend still worse than its members on 03? (uses freshly rerun npy)"""
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import dpcommon as C  # noqa: E402
import q1f as F  # noqa: E402

va = C.load("val")
y = va.V.to_numpy()
D = os.path.join(ROOT, "output")
ITEMS = [("q1_v3_val_DecompMC.npy", "DecompMC"),
         ("q1_v3_val_Stacked-DecompMC.npy", "Stacked-DecompMC(k=3)"),
         ("q1_v3_val_Stacked-Terms.npy", "Stacked-Terms(k=3)"),
         ("q1_v3_val_Terms.npy", "Terms"),
         ("q1_val_blend.npy", "最终等权融合（交付版）")]
rows = []
for f, name in ITEMS:
    rows.append(F.eval_tail(y, np.load(D + "\\" + f), name))
d = F.report_tail(rows)
print("=== 03（折外编码，重跑后）===")
print(d[["model", "R2", "spearman", "R@20_V2", "R@50_V2", "R@20_V05", "R@50_V05",
         "minVhat", "n_pred_lt2", "n_pred_lt05"]].to_string(index=False))
d.to_csv(D + r"\q1f_blend_recheck_oof.csv", index=False, encoding="utf-8-sig")
print("\n对照（折外修复前的同一张表）：")
print("  DecompMC            R2 0.8463  R@20_V2 16  R@20_V05  8  minVhat 0.2538  pred<0.5 1")
print("  最终等权融合        R2 0.8617  R@20_V2 13  R@20_V05  7  minVhat 0.6885  pred<0.5 0")
