"""Q2: QUBO modeling, solving and cost attribution for single-point choice (X fixed to NO2).

min_{a,b} V̂(a,b): A, B one-hot over 52 elements => 104 binary vars.
One-hot makes the bilinear objective exact in QUBO; quantify bit width and 8-bit precision cost.
"""

from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dpcommon as C

warnings.filterwarnings("ignore")

OUT = C.OUT_DIR
N = 52
N_VAR = 2 * N


# ---------------------------------------------------------------------------
# 1 QUBO construction (pure numpy, analytic)
# ---------------------------------------------------------------------------
def build_qubo(T: np.ndarray, penalty: float):
    """Build QUBO over (nA+nB) vars for min_{a,b} T_ab; return (Q, offset).

    Valid one-hot configs give H == T_ab exactly; penalty P per block.
    """
    nA, nB = T.shape
    n = nA + nB
    Q = np.zeros((n, n), dtype=float)
    Q[:nA, nA:] = T / 2.0
    Q[nA:, :nA] = T.T / 2.0
    for blk, size in ((0, nA), (nA, nB)):
        block = np.full((size, size), penalty, dtype=float)
        np.fill_diagonal(block, -penalty)
        idx = np.arange(blk, blk + size)
        Q[np.ix_(idx, idx)] = block
    return Q, 2.0 * penalty


def onehot_energies(Q: np.ndarray, offset: float, T: np.ndarray) -> np.ndarray:
    """QUBO energy of all valid one-hot pairs (vectorized, same shape as T)."""
    nA, nB = T.shape
    lin_a = np.diag(Q)[:nA]
    lin_b = np.diag(Q)[nA:nA + nB]
    cross = Q[:nA, nA:] + Q[nA:, :nA].T
    return offset + lin_a[:, None] + lin_b[None, :] + cross


def ising_from_qubo(Q: np.ndarray):
    """Ising coefficients: J_ij = q_ij/4, h_i = q_ii/2 + ¼Σ_k(q_ik + q_ki).

    Note the sum in h_i is row sum + column sum (2× row sum when symmetric).
    """
    off = Q.copy()
    np.fill_diagonal(off, 0.0)
    row = off.sum(axis=1)
    col = off.sum(axis=0)
    return off / 4.0, np.diag(Q) / 2.0 + (row + col) / 4.0


def ising_energy_onehot(J, h, i, j):
    x = np.zeros(N_VAR)
    x[i] = 1.0
    x[N + j] = 1.0
    s = 2 * x - 1
    return float(h @ s + s @ J @ s)


def dynamic_range(J, h):
    vals = np.concatenate([np.abs(J).ravel(), np.abs(h).ravel()])
    nz = vals[vals > 1e-12]
    return float(nz.max() / nz.min()) if len(nz) else 0.0


def blockwise_ranges(J, h):
    """Per-block coefficient ranges: cross-block J / within-row penalty J / local field h."""
    cross = np.abs(J[:N, N:]).ravel()
    within = np.abs(np.concatenate([J[:N, :N].ravel(), J[N:, N:].ravel()]))
    ab = np.abs(h)
    out = {}
    for name, v in (("目标跨块 J", cross), ("行内罚项 J", within), ("局域场 h", ab)):
        nz = v[v > 1e-12]
        out[name] = (float(nz.min()), float(nz.max()),
                     float(nz.max() / nz.min()) if len(nz) else float("inf"))
    return out


# ---------------------------------------------------------------------------
def main():
    T_df = pd.read_csv(os.path.join(OUT, "q2_table_NO2.csv"), index_col=0)
    elems = list(T_df.index)
    T = T_df.to_numpy(dtype=float)
    a_idx, b_idx = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    t_flat = T.ravel()
    kb = int(np.argmin(t_flat))
    print(f"X=NO2 的 V̂ 表 {T.shape}  min={T.min():.4f}  max={T.max():.4f}")
    print(f"V̂ 穷举最优（代理模型内部基准）: A={elems[kb // N]}, B={elems[kb % N]}, V̂={t_flat[kb]:.4f}")

    # ================================================================
    print("\n" + "=" * 80)
    print("一、QUBO 构造正确性：合法 one-hot 上 QUBO 能量必须严格等于 V̂")
    print("=" * 80)
    rows = []
    for name, div in [("S1 原始 V̂ 单位", 1.0),
                      ("S2 归一到 [0,1]", float(T.max())),
                      ("S3 归一到 [0,10]", float(T.max()) / 10.0)]:
        Tn = T / div
        for pmul in (2.0, 3.0, 5.0):
            pen = pmul * float(Tn.max())
            Q, off = build_qubo(Tn, pen)
            E = onehot_energies(Q, off, Tn)
            err = float(np.abs(E - Tn).max())
            J, h = ising_from_qubo(Q)
            vmax = max(np.abs(J).max(), np.abs(h).max())
            dr = dynamic_range(J, h)
            bits = int(np.ceil(np.log2(max(dr, 1.000001)))) + 1
            rows.append({"归一化": name, "除数": div, "罚系数倍数": pmul, "罚系数 P": pen,
                         "|QUBO−V̂|max": err, "max|Ising|": vmax,
                         "动态范围": dr, "所需位宽": bits})
            print(f"  {name:16s} P={pen:9.5f}  |QUBO−V̂|max={err:.2e}  "
                  f"max|Ising|={vmax:11.4f}  DR={dr:10.2f}  需 {bits} 位")
    df_cost = pd.DataFrame(rows)
    assert df_cost["|QUBO−V̂|max"].max() < 1e-9, "QUBO 构造有误"

    # ================================================================
    div = float(T.max())
    Tn = T / div
    pen = 5.0 * float(Tn.max())
    Q, off = build_qubo(Tn, pen)
    print(f"\n代表配置：V̂ 归一到 [0,1]（除数 {div:.4f}），罚系数 P={pen:.4f}")
    n_cross = N * N
    n_within = 2 * N * (N - 1)
    print(f"  变量 {N_VAR}；矩阵 {Q.shape}；非零元 {int((Q != 0).sum())}"
          f"（目标跨块耦合 {n_cross} 项 + 行内罚项耦合 {n_within} 项）")

    # ================================================================
    print("\n" + "=" * 80)
    print("二、QUBO → Ising，以及 8 位整数约束的精度成本")
    print("=" * 80)
    J, h = ising_from_qubo(Q)
    jmax, hmax = float(np.abs(J[:N, N:]).max()), float(np.abs(h).max())
    vmax = max(float(np.abs(J).max()), hmax)
    dr = dynamic_range(J, h)
    print(f"  max|J_ij| = {np.abs(J).max():.6f}（其中目标跨块 J 最大 {jmax:.6f}）")
    print(f"  max|h_i|  = {hmax:.4f}   ← 罚项让每个 h_i 累积 51 个同行邻居")
    print("\n  逐块系数范围（逐项成本的核心）:")
    for name, (lo, hi, r) in blockwise_ranges(J, h).items():
        print(f"    {name:12s} [{lo:12.6f}, {hi:12.6f}]   块内动态范围 {r:10.1f}")
    print(f"\n  全局动态范围 DR = {dr:.2f}  ⇒  理论需 {int(np.ceil(np.log2(dr)))+1} 位，硬件只有 8 位")
    s = vmax / 127.0
    print(f"  按 max|·|→127 缩放的格点步长 s = {s:.6f}")
    print(f"  目标耦合换算到整数字面量：{jmax/s:.4f}   "
          f"{'→ 全部被抹平为 0' if jmax / s < 0.5 else '→ 仍可分辨'}")

    J8, h8 = np.round(J / s) * s, np.round(h / s) * s
    E_full = np.array([[ising_energy_onehot(J, h, i, j) for j in range(N)] for i in range(N)])
    E_8bit = np.array([[ising_energy_onehot(J8, h8, i, j) for j in range(N)] for i in range(N)])
    rk = np.argsort(np.argsort(E_full.ravel()))
    rk8 = np.argsort(np.argsort(E_8bit.ravel()))
    ib, jb = np.unravel_index(np.argmin(E_full), E_full.shape)
    ib8, jb8 = np.unravel_index(np.argmin(E_8bit), E_8bit.shape)
    print(f"\n  【决策质量】")
    print(f"    全精度 Ising 最优: {elems[ib]}-{elems[jb]}  E={E_full[ib, jb]:.6f}")
    print(f"    8 位格点  最优: {elems[ib8]}-{elems[jb8]}  E={E_8bit[ib8, jb8]:.6f}")
    print(f"    全精度最优在 8 位模型中的名次: {rk8[kb]+1} / {N*N}")
    print(f"    8 位模型可分辨能量值个数: {len(np.unique(np.round(E_8bit.ravel(), 12)))} / {N*N}")
    n_tie_top = int((np.round(E_8bit.ravel(), 12) == np.round(E_8bit.ravel().min(), 12)).sum())
    print(f"    8 位模型下并列最优的候选数: {n_tie_top}")

    np.save(os.path.join(OUT, "q2_qubo_matrix.npy"), Q)
    np.save(os.path.join(OUT, "q2_ising_J.npy"), J)
    np.save(os.path.join(OUT, "q2_ising_h.npy"), h)
    df_cost.to_csv(os.path.join(OUT, "q2_cost_analysis.csv"), index=False, encoding="utf-8-sig")

    # ================================================================
    print("\n" + "=" * 80)
    print("三、Kaiwu SDK 交叉校验与经典求解器（本地，不接真机）")
    print("=" * 80)
    import kaiwu as kw

    cfg = np.zeros(N_VAR, dtype=int)
    cfg[0], cfg[N] = 1, 1
    Qm = Q[:N, N:] + Q[N:, :N].T
    E_manual = float(off + Q[0, 0] + Q[N, N] + Qm[0, 0])
    E_sdk = float(kw.calculate_qubo_value(Q, off, cfg))
    print(f"  手算 QUBO 能量 = {E_manual:.8f}")
    print(f"  SDK  计算能量 = {E_sdk:.8f}   一致: {abs(E_manual - E_sdk) < 1e-9}")
    print(f"  该组合的 V̂/div = {Tn[0, 0]:.8f}    一致: {abs(E_manual - Tn[0, 0]) < 1e-9}")

    for fname, fn in [("calculate_qubo_matrix_bit_width", lambda: kw.calculate_qubo_matrix_bit_width(Q)),
                      ("get_dynamic_range_metric", lambda: kw.get_dynamic_range_metric(Q))]:
        try:
            print(f"  {fname}(Q) = {fn()}")
        except Exception as e:
            print(f"  {fname} 失败: {type(e).__name__}: {e}")

    # --- direct truncation ---
    print("\n  【直接截断法 adjust_qubo_matrix_precision】")
    try:
        Q8 = np.asarray(kw.adjust_qubo_matrix_precision(Q, bit_width=8), dtype=float)
        E_q8 = onehot_energies(Q8, off, Tn)
        best8 = np.unravel_index(np.argmin(E_q8), E_q8.shape)
        print(f"    截断后 QUBO 非零元 {int((Q8 != 0).sum())}，"
              f"字面量范围 [{Q8.min():.0f}, {Q8.max():.0f}]")
        print(f"    截断后最优: {elems[best8[0]]}-{elems[best8[1]]}")
        print(f"    可分辨能量值个数: {len(np.unique(np.round(E_q8.ravel(), 10)))} / {N*N}")
        print(f"    与穷举最优一致: {(best8[0], best8[1]) == (kb // N, kb % N)}")
    except Exception as e:
        print(f"    失败: {type(e).__name__}: {e}")

    # --- classical solvers ---
    print("\n  【经典求解器】")
    try:
        model = kw.qubo_matrix_to_qubo_model(Q)
        opt = kw.classical.SimulatedAnnealingOptimizer()
        res = opt.solve_qubo(model)
        print(f"    SimulatedAnnealingOptimizer.solve_qubo 返回: {type(res)}")
        arr = np.asarray(res)
        print(f"      内容（截断显示）: {arr[:min(8, arr.size)]}")
    except Exception as e:
        print(f"    SimulatedAnnealing 失败: {type(e).__name__}: {e}")

    print(f"\n[输出] q2_qubo_matrix.npy / q2_ising_J.npy / q2_ising_h.npy / q2_cost_analysis.csv")


if __name__ == "__main__":
    main()
