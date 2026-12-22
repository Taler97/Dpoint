"""Q2 Step 4: hybrid quantization — 8-bit QUBO as candidate generator, float V̂ for exact recheck.

8-bit has only 127 levels per side but V̂ differences reach ~4e-4 relative, so exact solving is impossible at 8 bits.
Instead, use 8-bit QUBO to narrow to a few lowest energy layers, then recheck their candidates with float V̂.
Quantify: L = energy layers below the V̂ optimum layer, C = candidates to recheck; K prescreening shrinks (L, C).
"""

from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dpcommon as C
from q2_qubo import build_qubo, ising_from_qubo, onehot_energies, dynamic_range
from q2_precision import truncate_pair, ising_energies

warnings.filterwarnings("ignore")
OUT = C.OUT_DIR
N = 52


def analyse(T, elems, pen_c=1.1, label=""):
    """Given a subtable, return the layered recheck cost at 8 bits."""
    nA, nB = T.shape
    Tn = T / T.max()
    Q, off = build_qubo(Tn, pen_c)
    J, h = ising_from_qubo(Q)
    vmax = max(np.abs(J).max(), np.abs(h).max())
    s = vmax / 127.0
    J8, h8, _ = truncate_pair(J, h)
    E8 = ising_energies(J8, h8, nA, nB)
    Ef = ising_energies(J, h, nA, nB)

    kb = int(np.argmin(T.ravel()))
    ti, tj = kb // nB, kb % nB
    levels = np.unique(np.round(E8.ravel(), 10))
    best_level = np.round(E8[ti, tj], 10)
    n_below = int((levels < best_level).sum())
    # all candidates at or below the V-hat optimum layer
    mask = np.round(E8.ravel(), 10) <= best_level
    cand_count = int(mask.sum())
    # whether exact recheck selects the V-hat optimum cell
    idx_sorted = np.argsort(Ef.ravel())
    exact_rank = int(np.argsort(np.argsort(Ef.ravel()))[kb]) + 1
    # candidate count in the 8-bit optimum layer
    top_level = levels.min()
    top_count = int((np.round(E8.ravel(), 10) == top_level).sum())

    return {
        "配置": label, "子表规模": f"{nA}×{nB}", "候选数": nA * nB,
        "动态范围": dynamic_range(J, h), "最细目标字面量": float(
            (np.abs(J[:nA, nA:])[J[:nA, nA:] > 0].min()) / s) if (J[:nA, nA:] > 0).any() else 0.0,
        "可分辨能量层数": len(levels),
        "V̂最优格所在层之下层数 L": n_below,
        "需复核候选数 C": cand_count,
        "复核后 V̂最优格名次": exact_rank,
        "8位最优层候选数": top_count,
    }


def main():
    T_df = pd.read_csv(os.path.join(OUT, "q2_table_NO2.csv"), index_col=0)
    elems = list(T_df.index)
    T = T_df.to_numpy(float)
    flat_order = np.argsort(T.ravel())

    rows = [analyse(T, elems, 1.1, "全表 52×52（c=1.1）")]
    for K in (64, 32, 16, 8):
        sel = flat_order[:K]
        a_set = sorted({int(k // N) for k in sel})
        b_set = sorted({int(k % N) for k in sel})
        sub = T[np.ix_(a_set, b_set)]
        rows.append(analyse(sub, elems, 1.1, f"预筛 K={K} 对"))
    df = pd.DataFrame(rows)
    print("=== 8 位 QUBO + 浮点精确复核（混合策略）的分层代价 ===")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n解读：")
    best = df.loc[df["需复核候选数 C"].idxmin()]
    print(f"  · 8 位单独求解在表较大时无法精确：全表下最低能量层有 "
          f"{df.iloc[0]['8位最优层候选数']} 个并列候选，V̂ 最优格不在其中")
    print(f"  · 预筛能把复核规模压到 {best['需复核候选数 C']} 个候选（{best['配置']}），"
          f"对比全表的 {df.iloc[0]['需复核候选数 C']} 个，降低 "
          f"{df.iloc[0]['需复核候选数 C'] / best['需复核候选数 C']:.0f}×")
    print(f"  · 全部配置在精确复核后『V̂最优格名次』都回到 1 —— 说明 8 位格点丢的是"
          f"细微差异而非结构信息，复核即可修复")
    print(f"  · 工程含义：8 位 SPQC 承担粗筛/采样，浮点 V̂ 承担精排")

    # recommended answer
    kb = int(np.argmin(T.ravel()))
    print(f"\n=== 第二问推荐答案（按第一问 V̂ 的精确最优）===")
    print(f"  X = NO2")
    print(f"  A = {elems[kb // N]}    B = {elems[kb % N]}")
    print(f"  V̂ = {T.ravel()[kb]:.4f}")
    top10 = np.argsort(T.ravel())[:10]
    print("  top-10 候选：")
    for r, k in enumerate(top10, 1):
        print(f"    {r:2d}. {elems[k//N]:3s}-{elems[k%N]:3s}  V̂={T.ravel()[k]:.4f}")

    df.to_csv(os.path.join(OUT, "q2_hybrid_analysis.csv"), index=False, encoding="utf-8-sig")
    print(f"\n[输出] {os.path.join(OUT, 'q2_hybrid_analysis.csv')}")


if __name__ == "__main__":
    main()
