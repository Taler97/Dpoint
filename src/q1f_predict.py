# -*- coding: utf-8 -*-
"""Score candidates with the exported final Q1 model.

The model is the object dumped by ``q1f_submit.py --save-model``; it already
contains the out-of-fold encoders and the three-seed LightGBM heads.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import joblib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(ROOT, "output", "q1f_final.pkl"))
    ap.add_argument("--csv", required=True, help="candidate table with A, B, X and a_eq_b")
    ap.add_argument("--out", default="", help="optional CSV path for ranked predictions")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    missing = [c for c in ("A", "B", "X", "a_eq_b") if c not in df.columns]
    if missing:
        raise SystemExit("missing columns: %s" % missing)

    model = joblib.load(args.model)
    if isinstance(model, dict):
        import q1f as F
        pred = F.aggregate(model["model"].parts(df), model["agg"], None, gamma=None,
                           n_mc=model["n_mc"])
    else:
        pred = model.predict(df)
    pred = np.asarray(pred, dtype=float)

    out = df.copy()
    out["V_hat"] = pred
    cols = [c for c in ("id", "formula", "A", "B", "X", "V_hat") if c in out.columns]
    res = out[cols].sort_values("V_hat").reset_index(drop=True)
    res.insert(0, "rank", np.arange(1, len(res) + 1))

    print("rows: %d | min=%.4f  median=%.4f  max=%.4f"
          % (len(res), float(np.min(pred)), float(np.median(pred)), float(np.max(pred))))
    print(res.head(20).to_string(index=False, float_format=lambda v: "%.4f" % v))
    if args.out:
        res.to_csv(args.out, index=False, encoding="utf-8-sig")
        print("[output] %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
