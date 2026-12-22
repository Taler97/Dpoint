"""Q3 quantization analysis: (a) 8-bit feasibility of decomposition, (b) whether low-rank bilinear coupling helps.

Q1 completion gives V̂ ≈ μ + α_a + β_b + u_a·v_b, so the 52×52 table is near low-rank.
Test: replacing coupling with low-rank factors may reduce parameter count and dynamic range.
"""

from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dpcommon as C
from q2_qubo import build_qubo, onehot_energies, ising_from_qubo, dynamic_range, N
from q2_precision import ising_energies

warnings.filterwarnings("ignore")
OUT = C.OUT_DIR
X3 = ["O3", "NO2", "FO2"]


def truncate_pair(J, h, bits=8):
    hi = 2 ** (bits - 1) - 1
    m = max(float(np.abs(J).max()), float(np.abs(h).max()))
    s = m / hi
    return np.round(J / s) * s, np.round(h / s) * s, s


def quant_profile(T, T_obj, pen_c=1.1):
    """Build QUBO from T_obj; return 8-bit decision quality vs true optimum of T."""
    nA, nB = T_obj.shape
    To = T_obj / T_obj.max()
    Q, off = build_qubo(To, pen_c)
    J, h = ising_from_qubo(Q)
    J8, h8, s = truncate_pair(J, h)
    E8 = ising_energies(J8, h8, nA, nB)
    kb = np.unravel_index(np.argmin(T), T.shape)
    pos = int(np.where(np.argsort(E8.ravel()) == np.ravel_multi_index(kb, T.shape))[0][0]) + 1
    return {
        "全局DR": dynamic_range(J, h),
        "需位数": int(np.ceil(np.log2(max(dynamic_range(J, h), 1.001)))) + 1,
        "可分辨层数": len(np.unique(np.round(E8.ravel(), 10))),
        "最优格名次": pos,
        "精确命中": bool(np.unravel_index(np.argmin(E8), E8.shape) == kb),
    }


def main():
    elems = list(pd.read_csv(os.path.join(OUT, "q3_table_O3.csv"), index_col=0).index)
    tabs = {x: pd.read_csv(os.path.join(OUT, f"q3_table_{x}.csv"), index_col=0).to_numpy(float)
            for x in X3}

    # ================= (a) decomposition + triad =================
    print("=" * 96)
    print("(a) 分解法在 8 位下的可行性：三件套 = 预筛 K + log(1+V̂) + 罚系数下限")
    print("=" * 96)
    rows = []
    for x in X3:
        T = tabs[x]
        kb = np.unravel_index(np.argmin(T), T.shape)
        order = np.argsort(T.ravel())
        for K in (0, 64, 32, 16, 8, 4):     # 0 = no prescreening (full table)
            if K == 0:
                sub, label = T, f"X={x} 全表 52×52"
            else:
                sel = order[:K]
                a_set = sorted({int(k // N) for k in sel})
                b_set = sorted({int(k % N) for k in sel})
                sub = T[np.ix_(a_set, b_set)]
                label = f"X={x} 预筛 K={K}（{sub.shape[0]}×{sub.shape[1]}）"
            for tag, Tobj in [("原目标", sub), ("log(1+V̂)", np.log1p(sub))]:
                p = quant_profile(sub, Tobj)
                rows.append({"配置": label, "目标变换": tag, **p})
                print(f"  {label:28s} {tag:10s} DR={p['全局DR']:11.1f} "
                      f"需 {p['需位数']:2d} 位  层数={p['可分辨层数']:5d} "
                      f"名次={p['最优格名次']:4d}  精确={p['精确命中']}")
        print()

    # ================= (b) low-rank bilinear coupling =================
    print("=" * 96)
    print("(b) 低秩双线性耦合：γ_ab = Σ_r u_ar·v_br，能否缩小动态范围？")
    print("=" * 96)
    lowrank_rows = []
    for x in X3:
        T = tabs[x]
        kb = np.unravel_index(np.argmin(T), T.shape)
        U, S, Vt = np.linalg.svd(T - T.mean())
        print(f"\n  X={x}  奇异值前 10: {np.round(S[:10], 2)}")
        for k in (2, 4, 8, 16, 32):
            Tk = T.mean() + (U[:, :k] * S[:k]) @ Vt[:k]
            Tk = np.clip(Tk, 0, None)
            # does low-rank keep argmin / preserve order vs true table
            argmin_same = np.unravel_index(np.argmin(Tk), Tk.shape) == kb
            rho = float(pd.Series(T.ravel()).corr(pd.Series(Tk.ravel()), method="spearman"))
            p = quant_profile(T, Tk)
            lowrank_rows.append({"X": x, "秩 k": k,
                                 "参数个数": N * (k + 2),
                                 "argmin保持": argmin_same,
                                 "与真表Spearman": rho,
                                 "全局DR": p["全局DR"], "需位数": p["需位数"],
                                 "可分辨层数": p["可分辨层数"],
                                 "最优格名次": p["最优格名次"], "精确命中": p["精确命中"]})
            print(f"    秩 k={k:2d}  参数 {N*(k+2):5d}  argmin保持={argmin_same}  "
                  f"rho={rho:.4f}  DR={p['全局DR']:11.1f}  名次={p['最优格名次']:4d}")

    dfA = pd.DataFrame(rows)
    dfB = pd.DataFrame(lowrank_rows)
    print("\n" + "=" * 96)
    print("低秩耦合汇总：DR 是否随秩下降？")
    print("=" * 96)
    print(dfB.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    dfA.to_csv(os.path.join(OUT, "q3_quantize.csv"), index=False, encoding="utf-8-sig")
    dfB.to_csv(os.path.join(OUT, "q3_lowrank.csv"), index=False, encoding="utf-8-sig")
    print(f"\n[输出] q3_quantize.csv / q3_lowrank.csv")


if __name__ == "__main__":
    main()
