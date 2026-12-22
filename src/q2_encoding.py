"""Compare three one-hot encodings for a bilinear objective: can encoding avoid O(N) penalty accumulation?

Q2 objective V̂(a,b)=Σ T_ab x_a y_b is exactly bilinear, so the open question is how to encode the constraint.
Squared one-hot penalty makes h_i ≈ (N−1)P/2, growing linearly with block size N.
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


def stats(Q, label, note=""):
    J, h = ising_from_qubo(Q)
    hmax = float(np.abs(h).max())
    dr = dynamic_range(J, h)
    return {
        "编码": label,
        "变量数": Q.shape[0],
        "非零元": int((Q != 0).sum()),
        "max|h|": hmax,
        "max|h| / P": hmax / Q[np.argmax(np.abs(np.diag(Q))), np.argmax(np.abs(np.diag(Q)))] if False else None,
        "全局DR": dr,
        "需位数": int(np.ceil(np.log2(max(dr, 1.001)))) + 1,
        "备注": note,
    }


def build_joint_onehot(T, penalty):
    """B: single-block one-hot with 2704 vars; valid configs give energy T_k."""
    n = T.size
    Q = np.full((n, n), penalty, dtype=float)
    np.fill_diagonal(Q, T.ravel() - penalty)
    return Q, penalty


def build_elimination(T, penalty):
    """C: elimination encoding (drop last var per block), leaving only "at most one" pair penalties.

    Sets n=N−1, x_rest = 1−Σ_{a<n}x_a, same for y_rest; offset T_rr, plus linear and cross terms.
    """
    n = N - 1
    r = N - 1
    Q = np.zeros((2 * n, 2 * n))
    T_rr = T[r, r]
    cross = T[:n, :n] - T[:n, r][:, None] - T[r, :n][None, :] + T_rr
    Q[:n, n:] = cross / 2
    Q[n:, :n] = cross.T / 2
    lin_x = T[:n, r] - T_rr
    lin_y = T[r, :n] - T_rr
    np.fill_diagonal(Q, 0.0)
    Q[np.arange(n), np.arange(n)] += lin_x
    Q[n + np.arange(n), n + np.arange(n)] += lin_y
    for blk in (0, n):
        idx = np.arange(blk, blk + n)
        Q[np.ix_(idx, idx)] += penalty
        Q[idx, idx] -= penalty          # restore diagonal to pure linear terms
    return Q, T_rr


def eval_joint(Q, off, T):
    """Valid energies for single-block one-hot: offset + diagonal."""
    return off + np.diag(Q)


def eval_elimination(Q, off, T):
    """Energies of all valid configs under elimination, including the "rest" choice."""
    n = N - 1
    out = np.full((N, N), np.nan)
    # case 1: both x_a and y_b take first n
    lin_x = np.diag(Q)[:n]
    lin_y = np.diag(Q)[n:]
    cr = Q[:n, n:] + Q[n:, :n].T
    out[:n, :n] = off + lin_x[:, None] + lin_y[None, :] + cr
    # case 2: x takes rest (all 0), y takes first n
    out[n, :n] = off + lin_y
    # case 3: y takes rest
    out[:n, n] = off + lin_x
    # case 4: both take rest
    out[n, n] = off
    return out


def main():
    df = pd.read_csv(os.path.join(OUT, "q2_table_NO2.csv"), index_col=0)
    T = df.to_numpy(float)
    Tn = T / T.max()
    kb = int(np.argmin(T.ravel()))
    rows = []

    # ---------- A dual-block one-hot ----------
    Qa, offa = build_qubo(Tn, 5.0)
    Ea = onehot_energies(Qa, offa, Tn)
    err_a = float(np.abs(Ea - Tn).max())
    sa = stats(Qa, "A 双块 one-hot（104 变量，当前方案）", f"合法性误差 {err_a:.1e}")
    rows.append(sa)
    Ja, ha = ising_from_qubo(Qa)
    print(f"A 双块 one-hot      : 变量 {Qa.shape[0]:5d}  max|h|={np.abs(ha).max():9.2f}  "
          f"DR={dynamic_range(Ja, ha):12.1f}  合法性误差 {err_a:.1e}")

    # ---------- B joint one-hot ----------
    Qb, offb = build_joint_onehot(Tn, 5.0)
    Eb = eval_joint(Qb, offb, Tn)
    err_b = float(np.abs(Eb - Tn.ravel()).max())
    sb = stats(Qb, "B 联合 one-hot（2704 变量）", f"合法性误差 {err_b:.1e}")
    rows.append(sb)
    Jb, hb = ising_from_qubo(Qb)
    print(f"B 联合 one-hot      : 变量 {Qb.shape[0]:5d}  max|h|={np.abs(hb).max():9.2f}  "
          f"DR={dynamic_range(Jb, hb):12.1f}  合法性误差 {err_b:.1e}")

    # ---------- C elimination one-hot ----------
    Qc, offc = build_elimination(Tn, 1.1)
    Ec = eval_elimination(Qc, offc, Tn)
    err_c = float(np.nanmax(np.abs(Ec - Tn)))
    sc = stats(Qc, "C 消元 one-hot（102 变量）", f"合法性误差 {err_c:.1e}")
    rows.append(sc)
    Jc, hc = ising_from_qubo(Qc)
    print(f"C 消元 one-hot      : 变量 {Qc.shape[0]:5d}  max|h|={np.abs(hc).max():9.2f}  "
          f"DR={dynamic_range(Jc, hc):12.1f}  合法性误差 {err_c:.1e}")

    # ---------- verify h ~ (N−1)P/2 ----------
    print("\n=== 验证 h ≈ (N−1)P/2 的线性关系 ===")
    print(f"{'N (块内变量数)':>14s} {'实测 max|h|':>14s} {'理论 (N−1)P/2':>16s} {'全局DR':>14s} {'需位数':>7s}")
    preds = []
    for Nb, pen, tag in [(52, 5.0, "双块(当前)"), (51, 1.1, "消元(当前)")]:
        if tag.startswith("双块"):
            Qx, ox = build_qubo(Tn, pen)
        else:
            Qx, ox = build_elimination(Tn, pen)
        Jx, hx = ising_from_qubo(Qx)
        theo = (Nb - 1) * pen / 2
        drx = dynamic_range(Jx, hx)
        print(f"{Nb:14d} {np.abs(hx).max():14.2f} {theo:16.2f} {drx:14.1f} "
              f"{int(np.ceil(np.log2(max(drx,1.001))))+1:7d}")
        preds.append((Nb, len(Qx) // 2, Nb))

    # verify N dependence on prescreened subtable
    order = np.argsort(T.ravel())
    for K in (64, 32, 16, 8, 4):
        sel = order[:K]
        a_set = sorted({int(k // N) for k in sel})
        b_set = sorted({int(k % N) for k in sel})
        sub = T[np.ix_(a_set, b_set)]
        subn = sub / sub.max()
        Qx, ox = build_qubo(subn, 1.1)
        Jx, hx = ising_from_qubo(Qx)
        nA = sub.shape[0]
        theo = (nA - 1) * 1.1 / 2
        drx = dynamic_range(Jx, hx)
        print(f"{nA:14d} {np.abs(hx).max():14.4f} {theo:16.4f} {drx:14.1f} "
              f"{int(np.ceil(np.log2(max(drx,1.001))))+1:7d}   (预筛 K={K})")

    tbl = pd.DataFrame(rows)
    print("\n=== 三种编码对比 ===")
    print(tbl.drop(columns=["max|h| / P"]).to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    tbl.drop(columns=["max|h| / P"]).to_csv(
        os.path.join(OUT, "q2_onehot_encodings.csv"), index=False, encoding="utf-8-sig")
    print(f"\n[输出] {os.path.join(OUT, 'q2_onehot_encodings.csv')}")


if __name__ == "__main__":
    main()
