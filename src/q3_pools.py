"""Q3 deliverable supplement: per-row V̂ scoring for official pools 08/12.

Reuses the full grid q2_vhat_full_grid.csv, merges on (A,B,X), sorts by V̂ ascending.
Outputs output/q3_pool08_scored.csv (8112 rows) and q3_pool12_scored.csv (1587 rows).
"""

from __future__ import annotations

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dpcommon as C

OUT = C.OUT_DIR
KEY = ["A", "B", "X"]


def score(pool_name: str, tag: str) -> pd.DataFrame:
    grid = pd.read_csv(os.path.join(OUT, "q2_vhat_full_grid.csv"))
    pool = C.load(pool_name)
    cols = [c for c in ("id", "formula", "A", "B", "X", "a_eq_b") if c in pool.columns]
    df = pool[cols].merge(grid[KEY + ["V_hat"]], on=KEY, how="left")
    miss = int(df.V_hat.isna().sum())
    df = df.sort_values("V_hat").reset_index(drop=True)
    df.insert(0, "rank", range(1, len(df) + 1))
    path = os.path.join(OUT, f"q3_pool{tag}_scored.csv")
    df.to_csv(path, index=False, encoding="utf-8-sig")
    best = df.iloc[0]
    print(f"[{tag}] {len(df)} 行，缺失 {miss}；min V̂ = {best.V_hat:.4f} @ "
          f"{best.formula}（X={best.X}）")
    print("     top-5：" + "，".join(f"{r.formula}:{r.V_hat:.4f}" for r in df.head(5).itertuples()))
    print(f"[输出] {path}")
    return df


def main() -> None:
    d08 = score("q3_pool", "08")
    d12 = score("q3_blind", "12")
    # check report: full-pool optimum must equal min of the three tables
    mins = {}
    for x in ("O3", "NO2", "FO2"):
        t = pd.read_csv(os.path.join(OUT, f"q3_table_{x}.csv"), index_col=0)
        mins[x] = float(t.to_numpy().min())
    print("\n三张表的最小值:", {k: round(v, 4) for k, v in mins.items()},
          "→ 全局", min(mins.values()))
    assert abs(d08.V_hat.min() - min(mins.values())) < 1e-6, "08 池最优与三表最小值不一致"
    assert len(d08) == 8112 and len(d12) == 1587, "池行数不符"
    print("校验通过：08 池最优 = 三张表最小值；行数 8112 / 1587 与官方一致")


if __name__ == "__main__":
    main()
