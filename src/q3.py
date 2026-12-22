"""Q3: choose one of three X values plus two degrees of freedom (X ∈ {O3, NO2, FO2}, A,B each 52→1).

Q2 objective was exactly bilinear; Q3 becomes cubic (w·x·y) and cannot be written as a QUBO directly.
Route 1: naive exact quadraticization with z_ab = x_a y_b (2811 vars, 8112 couplings).
Route 2: decomposition, min_x min_{a,b}, three 104-var QUBOs; strictly equivalent and reuses Q2 machinery.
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

warnings.filterwarnings("ignore")
OUT = C.OUT_DIR
X3 = ["O3", "NO2", "FO2"]


def load_tables():
    grid = pd.read_csv(os.path.join(OUT, "q2_vhat_full_grid.csv"))
    elems = sorted(set(grid.A) | set(grid.B))
    tabs = {}
    for x in X3:
        sub = grid[grid.X == x]
        T = sub.pivot(index="A", columns="B", values="V_hat").loc[elems, elems]
        tabs[x] = T.to_numpy(float)
    return elems, tabs


def build_naive_three_way(tabs, penalty_y=5.0, penalty_z=20.0):
    """Route 1: exact quadraticization via auxiliary z_ab = x_a y_b.

    Layout [ w(3) | x(52) | y(52) | z(2704) ]; objective Σ T^x_ab · w_x · z_ab.
    Constraints: three squared one-hot penalties plus z_ab consistency penalty.
    """
    nx, na, nb = len(X3), N, N
    nz = na * nb
    n = nx + na + nb + nz
    Q = np.zeros((n, n), dtype=float)
    iw, ix, iy, iz = 0, nx, nx + na, nx + na + nb

    # ---- objective: Σ T^x_ab · w_x · z_ab (fill half symmetrically) ----
    for k, x in enumerate(X3):
        Tn = tabs[x] / max(v.max() for v in tabs.values())
        for a in range(na):
            for b in range(nb):
                z = iz + a * nb + b
                Q[iw + k, z] += Tn[a, b] / 2
                Q[z, iw + k] += Tn[a, b] / 2

    # ---- squared one-hot penalties for the three blocks ----
    def add_onehot(offset, size, pen):
        idx = np.arange(offset, offset + size)
        blk = np.full((size, size), pen)
        np.fill_diagonal(blk, -pen)
        Q[np.ix_(idx, idx)] += blk

    add_onehot(iw, nx, penalty_y)
    add_onehot(ix, na, penalty_y)
    add_onehot(iy, nb, penalty_y)

    # ---- z_ab = x_a·y_b via standard violation penalty ----
    # z=1 iff x_a=y_b=1; use expansion of P·(z − x_a − y_b + 1)² (0 when consistent)
    for a in range(na):
        for b in range(nb):
            z = iz + a * nb + b
            xa, yb = ix + a, iy + b
            # expand (z − x_a − y_b + 1)^2, keep terms with >0 variables
            # = z² + xa² + yb² + 1 − 2zxa − 2zyb + 2z − 2xa − 2yb + 2 xa yb
            Q[z, z] += penalty_z * (1 - 2 - 2)   # merge z²(=z) and −2z: 1*z + (−2)*z => −1*z
            Q[xa, xa] += penalty_z * (1 - 2)
            Q[yb, yb] += penalty_z * (1 - 2)
            Q[z, xa] += penalty_z * (-2) / 2
            Q[xa, z] += penalty_z * (-2) / 2
            Q[z, yb] += penalty_z * (-2) / 2
            Q[yb, z] += penalty_z * (-2) / 2
            Q[xa, yb] += penalty_z * 2 / 2
            Q[yb, xa] += penalty_z * 2 / 2
    offset = 0.0
    return Q, offset, (iw, ix, iy, iz, nz)


def encodings_stats(Q, label, note=""):
    J, h = ising_from_qubo(Q)
    dr = dynamic_range(J, h)
    return {
        "方案": label,
        "变量数": Q.shape[0],
        "非零元": int((Q != 0).sum()),
        "max|h|": float(np.abs(h).max()),
        "全局DR": dr,
        "需位数": int(np.ceil(np.log2(max(dr, 1.001)))) + 1,
        "备注": note,
    }


def main():
    elems, tabs = load_tables()
    print(f"元素 {len(elems)}；X 族 {X3}")
    for x in X3:
        T = tabs[x]
        k = int(np.argmin(T))
        print(f"  {x:4s}: min={T.min():8.4f} ({elems[k//N]}-{elems[k%N]})"
              f"  median={np.median(T):8.4f}  max={T.max():8.4f}")

    # ---------- brute-force global optimum ----------
    best = None
    for x in X3:
        T = tabs[x]
        k = int(np.argmin(T))
        if best is None or T.ravel()[k] < best[2]:
            best = (x, (k // N, k % N), float(T.ravel()[k]))
    print(f"\n穷举全局最优（V̂ 内部基准）: X={best[0]}, A={elems[best[1][0]]}, "
          f"B={elems[best[1][1]]}, V̂={best[2]:.4f}")

    # ---------- check against official pools ----------
    pool8 = C.load("q3_pool")
    blind12 = C.load("q3_blind")
    m = {x: tabs[x] for x in X3}
    def score(df):
        v = []
        for _, r in df.iterrows():
            a, b, x = elems.index(r.A), elems.index(r.B), r.X
            v.append(m[x][a, b])
        return np.array(v)
    pv, bv = score(pool8), score(blind12)
    print(f"  官方全量池 08: {len(pool8)} 行，V̂ 最小 {pv.min():.4f} 于 "
          f"{pool8.iloc[int(np.argmin(pv))].formula}")
    print(f"  盲池 12     : {len(blind12)} 行，V̂ 最小 {bv.min():.4f} 于 "
          f"{blind12.iloc[int(np.argmin(bv))].formula}")

    # ---------- route 1: naive cubic quadraticization ----------
    print("\n" + "=" * 84)
    print("路线 1：朴素精确二次化（w·x·y 三阶 -> 引入 z_ab 辅助变量）")
    print("=" * 84)
    rows = []
    try:
        Q1m, off1, layout = build_naive_three_way(tabs)
        iw, ix, iy, iz, nz = layout
        print(f"  变量 {Q1m.shape[0]}（3 + 52 + 52 + {nz}）  "
              f"矩阵 {Q1m.shape[0]}×{Q1m.shape[0]} = {Q1m.size/1e6:.1f}M 元素")
        rows.append(encodings_stats(Q1m, "路线1 朴素二次化", "含 2704 个辅助 z 变量"))
    except MemoryError:
        print("  MemoryError：矩阵过大")
        rows.append({"方案": "路线1 朴素二次化", "变量数": 2811, "非零元": None,
                     "max|h|": None, "全局DR": None, "需位数": None, "备注": "MemoryError"})

    # ---------- route 2: decomposition ----------
    print("\n" + "=" * 84)
    print("路线 2：分解法（min_x min_{a,b}，对 3 个 X 各解一个 104 变量 QUBO）")
    print("=" * 84)
    dec_rows = []
    for x in X3:
        T = tabs[x]
        Q2m, off2 = build_qubo(T / T.max(), 5.0)
        st = encodings_stats(Q2m, f"路线2 子问题 X={x}", "104 变量，复用第二问机制")
        dec_rows.append(st)
        print(f"  X={x:4s}: 变量 {Q2m.shape[0]}  max|h|={st['max|h|']:8.2f}  "
              f"DR={st['全局DR']:10.1f}  需 {st['需位数']} 位")
    rows.extend(dec_rows)

    tbl = pd.DataFrame(rows)
    print("\n=== 两条路线的规模与精度画像 ===")
    print(tbl.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

    # ---------- correctness check of decomposition ----------
    print("\n" + "=" * 84)
    print("分解法正确性：每个 X 子问题的最优 = 该表的穷举最优（结构等价性）")
    print("=" * 84)
    ok = True
    for x in X3:
        T = tabs[x]
        Tn = T / T.max()
        Q2m, off2 = build_qubo(Tn, 5.0)
        E = onehot_energies(Q2m, off2, Tn)
        qb = np.unravel_index(np.argmin(E), E.shape)
        kb = np.unravel_index(np.argmin(T), T.shape)
        same = qb == kb
        ok &= same
        print(f"  X={x:4s}: 表最优={elems[kb[0]]}-{elems[kb[1]]}  "
              f"QUBO 最优={elems[qb[0]]}-{elems[qb[1]]}  一致={same}")
    print(f"\n  三个子问题全部一致: {ok}")
    print(f"  ⇒ min over 3 个子问题 = 全局最优 ({best[0]}, "
          f"{elems[best[1][0]]}-{elems[best[1][1]]}, V̂={best[2]:.4f})")

    os.makedirs(OUT, exist_ok=True)
    tbl.to_csv(os.path.join(OUT, "q3_routes.csv"), index=False, encoding="utf-8-sig")
    for x in X3:
        pd.DataFrame(tabs[x], index=elems, columns=elems).to_csv(
            os.path.join(OUT, f"q3_table_{x}.csv"), encoding="utf-8-sig")
    print(f"\n[输出] output/q3_routes.csv, output/q3_table_{{O3,NO2,FO2}}.csv")


if __name__ == "__main__":
    main()
