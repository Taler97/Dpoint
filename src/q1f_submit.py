# -*- coding: utf-8 -*-
r"""Q1 submission: no blending + MAP branch aggregation for holdout predictions.

Blending smoothed sharpness, so a single backbone + MAP aggregation is used.
Selection uses 02/03 only; 04 is scored once after the configuration is frozen.
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dpcommon as C
import q1f as F

warnings.filterwarnings("ignore")

# README's public positive X-family distribution (public metadata, not hidden labels)


class Final:
    """Final model: single backbone + chosen aggregation (no cross-model averaging)."""

    def __init__(self, backbone="gbdt", k=3, agg="map", theta=0.7, n_mc=1500, gamma=None,
                 features="full"):
        self.backbone, self.k, self.agg, self.theta, self.n_mc = backbone, k, agg, theta, n_mc
        self.gamma, self.features = gamma, features
        self.name = "Final = %s%s + %s" % (backbone, ("(k=%d)" % k) if backbone == "stacked" else "",
                                           agg if agg != "map" else "MAP(theta=%.1f)" % theta)

    def _make(self):
        if self.backbone == "stacked":
            return F.Stacked(k=self.k, n_mc=self.n_mc, features=self.features)
        return F.GBDT(n_mc=self.n_mc, features=self.features)

    def fit(self, df):
        self.m = self._make().fit(df)
        return self

    def parts(self, df):
        return self.m.parts(df)

    def predict(self, df):
        return F.aggregate(self.parts(df), self.agg, self.theta, gamma=self.gamma,
                           n_mc=self.n_mc)


def residual_analysis(va, pred):
    """Error by true-V decile (same as historical reports)."""
    df = pd.DataFrame({"V": va.V.to_numpy(), "pred": pred})
    df["bin"] = pd.qcut(df.V, 10, labels=False, duplicates="drop")
    rows = []
    for b, sub in df.groupby("bin"):
        rows.append({"十分位": int(b) + 1, "n": len(sub),
                     "真实V均值": sub.V.mean(), "预测V均值": sub.pred.mean(),
                     "残差MAE": float(np.mean(np.abs(sub.V - sub.pred))),
                     "残差bias": float(np.mean(sub.pred - sub.V))})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="stacked", choices=["stacked", "gbdt"])
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--features", default="oof",
                    choices=["full", "static", "oof", "hybrid"],
                    help="full=原口径; static=去掉目标编码; oof=目标编码改折外(推荐); hybrid=静态分类器+全特征头")
    ap.add_argument("--agg", default="map", help="mix / map / temp8 ...")
    ap.add_argument("--theta", type=float, default=0.7)
    ap.add_argument("--n-mc", type=int, default=1500)
    ap.add_argument("--out", default="q1f_holdout_predictions.csv")
    ap.add_argument("--save-model", default="", help="optional path to joblib-dump the fitted model")
    args = ap.parse_args()

    tr, va, ho = C.load("train"), C.load("val"), C.load("holdout")
    all_lab = pd.concat([tr, va], ignore_index=True)
    all_lab["pair"] = all_lab["A"] + "-" + all_lab["B"]
    y = va.V.to_numpy()

    model = Final(args.backbone, args.k, args.agg, args.theta, args.n_mc,
                  features=args.features)
    print("最终模型：%s" % model.name)
    print("训练 02 = %d 行；验证 03 = %d 行；holdout 04 = %d 行" % (len(tr), len(va), len(ho)))
    print("03 尾部：V<2 有 %d 条，V<0.5 有 %d 条" % (int((y < 2).sum()), int((y < 0.5).sum())))

    # --- 1) train on 02 / score on 03: sole basis for model selection ---
    model.fit(tr)
    p_va = model.predict(va)
    r = F.eval_tail(y, p_va, model.name + " @03")
    ok, why = F.judge(r)
    print("\n=== 03（模型选择集）===")
    print(F.report_tail([r]).to_string(index=False, float_format=lambda v: "%.4f" % v))
    print("验收判定（方案 §3）：%s" % ("全部通过" if ok else "未通过 -> " + why))

    print("\n=== 误差结构（按真实 V 十分位，03）===")
    print(residual_analysis(va, p_va).round(3).to_string(index=False))

    # --- 2) refit on 02 ∪ 03, score 04 ---
    print("\n=== 02 ∪ 03（%d 行）重拟合，对 04 打分 ===" % len(all_lab))
    fin = Final(args.backbone, args.k, args.agg, args.theta, args.n_mc,
                features=args.features).fit(all_lab)
    p_ho = fin.predict(ho)

    sub = ho[["id", "formula", "A", "B", "X", "a_eq_b"]].copy()
    sub["V_hat"] = p_ho
    sub = sub.sort_values("V_hat").reset_index(drop=True)
    sub.insert(0, "rank", np.arange(1, len(sub) + 1))
    path = os.path.join(C.OUT_DIR, args.out)
    sub.to_csv(path, index=False, encoding="utf-8-sig")
    print("[输出] %s" % path)

    print("\n=== 预测分布诊断 ===")
    print("  min=%.4f  median=%.4f  max=%.4f" % (p_ho.min(), np.median(p_ho), p_ho.max()))
    for thr in (0.5, 1.0, 2.0, 5.0, 7.84):
        n_h = int((p_ho < thr).sum())
        exp_h = float((all_lab.V < thr).mean()) * len(ho)
        print("  V_hat < %5.2f : holdout %4d 行   按训练集经验占比外推应约 %6.1f 行"
              % (thr, n_h, exp_h))
    vals, cnt = np.unique(np.round(p_ho, 6), return_counts=True)
    top = np.argsort(-cnt)[:3]
    print("  并列检查：唯一取值 %d 个；最密集 %s"
          % (len(vals), "，".join("%.4f x %d 行" % (vals[i], cnt[i]) for i in top)))
    print("  （MAP 会把一批行钉在金属支下界；下游 QUBO 归一化用 min/max，需知晓动态范围）")

    print("\n=== 预测最优的 top-20 ===")
    print(sub.head(20)[["rank", "formula", "A", "B", "X", "V_hat"]].to_string(
        index=False, float_format=lambda v: "%.4f" % v))

    sub.to_pickle(os.path.join(C.OUT_DIR, "q1f_holdout_pred.pkl"))
    if args.save_model:
        import joblib
        joblib.dump({"model": fin.m, "agg": args.agg, "n_mc": args.n_mc},
                    args.save_model, compress=3)
        print("[模型] %s" % args.save_model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
