"""第二问 Step 3：8 位精度约束的逐项成本核算与缓解方案

上一节（q2_qubo.py）已确认
--------------------------
· QUBO 构造是**精确**的：合法 one-hot 上 QUBO 能量严格等于 V̂（偏差 0）
· 但 Ising 的局域场 h_i 因罚项累积 51 个同行邻居而达到 ~130，
  而目标跨块耦合最小仅 0.000658，全局动态范围 DR ≈ 2.0e5 => 需 19 位
· 硬件只有 8 位 [−128,127]，直接按 max|·| 缩放后
  目标耦合的字面量仅 0.12 => 全部被抹成 0

本节做两件事
------------
A. 把 Kaiwu SDK 的四种降精度方法逐一量化：变量数膨胀、可分辨能量级数、
   是否还能找回穷举最优。
B. 测试两类缓解方案并给出量化收益：
   B1 罚系数取最小可行值（当前 c=5，可降到 c≈1.1）
   B2 先用第一问模型做候选预筛（52×52 -> K×K），让目标系数的**内部**动态范围
      落到 8 位格点能分辨的量级
"""

from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dpcommon as C
from q2_qubo import (N, N_VAR, build_qubo, ising_from_qubo, onehot_energies,
                     blockwise_ranges, dynamic_range)

warnings.filterwarnings("ignore")
OUT = C.OUT_DIR


def truncate_pair(J, h, bits=8):
    """把 J 与 h 用**同一个**缩放因子压到 8 位格点上（直接截断法的原理）。"""
    hi = 2 ** (bits - 1) - 1
    m = max(float(np.abs(J).max()), float(np.abs(h).max()))
    if m == 0:
        return J.copy(), h.copy(), 1.0
    s = m / hi
    return np.round(J / s) * s, np.round(h / s) * s, s


def decision_quality(E, T, elems, kb):
    """给定 (K×K) 能量矩阵，返回最优、可分辨级数、V̂最优格名次。"""
    flat = E.ravel()
    u = np.unique(np.round(flat, 10))
    ib = np.unravel_index(np.argmin(E), E.shape)
    rank = int(np.argsort(np.argsort(flat))[kb]) + 1
    return {
        "最优": f"{elems[ib[0]]}-{elems[ib[1]]}",
        "可分辨级数": len(u),
        "候选数": flat.size,
        "V̂最优格名次": rank,
        "最优并列数": int((np.round(flat, 10) == np.round(flat.min(), 10)).sum()),
    }


def ising_energies(J, h, nA, nB=None):
    """所有合法 one-hot 组合的 Ising 能量（向量化）。"""
    nB = nA if nB is None else nB
    n = nA + nB
    E = np.zeros((nA, nB))
    xb = np.eye(nB)
    for i in range(nA):
        S = -np.ones((nB, n))
        S[:, i] = 1.0
        S[:, nA:] = 2 * xb - 1
        E[i] = S @ h + np.einsum("ij,jk,ik->i", S, J, S)
    return E


def main():
    T_df = pd.read_csv(os.path.join(OUT, "q2_table_NO2.csv"), index_col=0)
    elems = list(T_df.index)
    T = T_df.to_numpy(float)
    tmax = float(T.max())
    Tn = T / tmax
    kb = int(np.argmin(T.ravel()))
    truth = (kb // N, kb % N)

    print("=" * 84)
    print("A. 四种降精度方法的量化对比（目标：把 Ising 系数压进 8 位 [−128,127]）")
    print("=" * 84)
    import kaiwu as kw

    rows = []

    def record(method, nvar, bits_note, E_onehot=None, extra=""):
        d = {"方法": method, "变量数": nvar, "说明": bits_note}
        if E_onehot is not None:
            d.update(decision_quality(E_onehot, Tn, elems, kb))
        d["备注"] = extra
        rows.append(d)
        print(f"  {method:26s} 变量 {nvar:5d}  {bits_note}")
        if E_onehot is not None:
            q = decision_quality(E_onehot, Tn, elems, kb)
            print(f"      最优={q['最优']:8s} 可分辨级数={q['可分辨级数']:4d}/{q['候选数']} "
                  f"V̂最优格名次={q['V̂最优格名次']:4d} 并列={q['最优并列数']}")

    # ---- 基准：不做任何降精度 ----
    pen = 5.0
    Q, off = build_qubo(Tn, pen)
    E_ref = onehot_energies(Q, off, Tn)
    record("无（全精度 QUBO）", N_VAR, "动态范围需 19 位", E_ref)

    # ---- 方法一：直接截断 ----
    try:
        Q8 = np.asarray(kw.adjust_qubo_matrix_precision(Q, bit_width=8), dtype=float)
        factor = np.abs(Q8).max() / np.abs(Q).max() if np.abs(Q).max() > 0 else 1.0
        E_t = onehot_energies(Q8, off * factor, Tn)
        record("① 直接截断", Q8.shape[0], f"非零 {int((Q8 != 0).sum())}", E_t,
               "目标耦合被抹平")
    except Exception as e:
        record("① 直接截断", -1, f"失败 {type(e).__name__}", None, str(e)[:60])

    # ---- 方法二：动态范围压缩 ----
    try:
        J, h = ising_from_qubo(Q)
        mut = kw.perform_precision_adaption_mutate(J)
        nv = mut[0].shape[0] if isinstance(mut, (tuple, list)) else np.asarray(mut).shape[0]
        record("② 动态范围压缩", int(nv), "保持解不变，视矩阵可压缩空间",
               None, "需真机/求解器验证解等价性")
    except Exception as e:
        record("② 动态范围压缩", -1, f"失败 {type(e).__name__}", None, str(e)[:60])

    # ---- 方法三：变量拆分 ----
    try:
        J, h = ising_from_qubo(Q)
        sp = kw.perform_precision_adaption_split(J)
        if isinstance(sp, (tuple, list)) and len(sp) >= 2:
            split_mat, last_idx = sp[0], sp[1]
            nv = np.asarray(split_mat).shape[0]
            record("③ 变量拆分", int(nv), f"原 {N_VAR} -> {int(nv)} 变量",
                   None, f"比特膨胀 {nv / N_VAR:.2f}×")
        else:
            record("③ 变量拆分", int(np.asarray(sp).shape[0]), "返回值非预期结构", None, str(type(sp)))
    except Exception as e:
        record("③ 变量拆分", -1, f"失败 {type(e).__name__}", None, str(e)[:70])

    # ---- 方法四：PrecisionReducer ----
    try:
        red = kw.PrecisionReducer()
        out = red.reduce(J) if hasattr(red, "reduce") else None
        record("④ PrecisionReducer", -1, "自适应截断+拆分组合", None,
               "接口需进一步确认" if out is None else "ok")
    except Exception as e:
        record("④ PrecisionReducer", -1, f"失败 {type(e).__name__}", None, str(e)[:60])

    dfA = pd.DataFrame(rows)

    # ================================================================
    print("\n" + "=" * 84)
    print("B. 缓解方案：缩短动态范围后，8 位能否找回V̂最优格")
    print("=" * 84)
    rowsB = []

    def run_case(name, Tc, pen_c, note=""):
        Tcn = Tc / Tc.max()
        Q_, off_ = build_qubo(Tcn, pen_c)
        J_, h_ = ising_from_qubo(Q_)
        vmax = max(np.abs(J_).max(), np.abs(h_).max())
        s = vmax / 127.0
        J8, h8, step = truncate_pair(J_, h_)
        E8 = ising_energies(J8, h8, Tc.shape[0], Tc.shape[1])
        Ef = ising_energies(J_, h_, Tc.shape[0], Tc.shape[1])
        kb_ = int(np.argmin(Tc.ravel()))
        q8 = decision_quality(E8, Tcn, elems, kb_)
        qf = decision_quality(Ef, Tcn, elems, kb_)
        dr = dynamic_range(J_, h_)
        jm = float(np.abs(J_[:Tc.shape[0], Tc.shape[0]:]).max())
        rowsB.append({
            "方案": name, "子问题规模": f"{Tc.shape[0]}×{Tc.shape[1]}",
            "罚系数 c": pen_c / Tcn.max() if Tcn.max() > 0 else pen_c,
            "动态范围 DR": dr, "目标耦合字面量": jm / s,
            "全精度最优": qf["最优"], "8位最优": q8["最优"],
            "8位可分辨级数": q8["可分辨级数"], "候选数": q8["候选数"],
            "V̂最优格名次": q8["V̂最优格名次"], "备注": note,
        })
        print(f"  {name:30s} {Tc.shape[0]:3d}×{Tc.shape[1]:<3d} DR={dr:11.1f} "
              f"字面量={jm/s:7.4f} 级数={q8['可分辨级数']:4d}/{q8['候选数']:5d} "
              f"V̂最优格名次={q8['V̂最优格名次']:5d}")

    print("  —— B1 罚系数取最小可行值（原先 c=5，理论上 c>1 即可保证 one-hot 不被破坏）")
    for c in (5.0, 2.0, 1.1):
        run_case(f"B1 全表 52×52, c={c}", T, c, "罚系数倍数")
    print("\n  —— B2 候选预筛：按 |V̂| 取最小的 K 个元素对，诱导出的子表")
    flat_order = np.argsort(T.ravel())
    for K in (64, 32, 16):
        sel = flat_order[:K]
        a_set = sorted({int(k // N) for k in sel})
        b_set = sorted({int(k % N) for k in sel})
        sub = T[np.ix_(a_set, b_set)]
        run_case(f"B2 预筛 K={K} 对", sub, 1.1,
                 f"实际子表 {sub.shape[0]}×{sub.shape[1]}")

    dfB = pd.DataFrame(rowsB)
    print("\n" + dfB.to_string(index=False))

    # ================================================================
    print("\n" + "=" * 84)
    print("C. 逐项成本汇总（题面要求逐项说明代价）")
    print("=" * 84)
    J, h = ising_from_qubo(Q)
    br = blockwise_ranges(J, h)
    cost = [
        ("逻辑比特数", f"{N_VAR}（52 A 位 + 52 B 位 one-hot）"),
        ("Ising 比特数", f"{N_VAR + 1}（SPQC 不支持线性项，转 Ising 时自动加 1 个辅助比特）"),
        ("二次耦合数", f"{N*N} 跨块（目标）+ {2*N*(N-1)} 行内（罚项）= {N*N + 2*N*(N-1)}"),
        ("矩阵非零元", f"{int((Q != 0).sum())} / {N_VAR*N_VAR}（稠密度 {100*(Q != 0).mean():.1f}%）"),
        ("目标系数范围", f"J_cross ∈ [{br['目标跨块 J'][0]:.6f}, {br['目标跨块 J'][1]:.6f}]，内部 DR {br['目标跨块 J'][2]:.1f}"),
        ("罚项系数", f"J_within = {br['行内罚项 J'][1]:.4f}（单一值）"),
        ("局域场范围", f"h ∈ [{br['局域场 h'][0]:.2f}, {br['局域场 h'][1]:.2f}]"),
        ("全局动态范围", f"{dynamic_range(J, h):.1f} ⇒ 需 {int(np.ceil(np.log2(dynamic_range(J,h))))+1} 位"),
        ("硬件精度", "8 位有符号整数 [−128, 127]"),
        ("精度缺口", f"{int(np.ceil(np.log2(dynamic_range(J,h))))+1 - 8} 位"),
        ("8 位后目标分辨率", f"字面量 {np.abs(J[:N, N:]).max()/(max(np.abs(J).max(), np.abs(h).max())/127):.4f} < 0.5 ⇒ 归零"),
        ("8 位后可分辨级数", f"{len(np.unique(np.round(onehot_energies(Q, off, Tn), 10)))}（全精度）→ 需实测"),
        ("穷举代价", f"{N*N} 次评估（可行，故本题 QUBO 的价值在采样与扩展性，不在单点求解）"),
    ]
    for k, v in cost:
        print(f"  {k:16s}: {v}")

    os.makedirs(OUT, exist_ok=True)
    dfA.to_csv(os.path.join(OUT, "q2_precision_methods.csv"), index=False, encoding="utf-8-sig")
    dfB.to_csv(os.path.join(OUT, "q2_penalty_mitigation.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(cost, columns=["成本项", "数值/说明"]).to_csv(
        os.path.join(OUT, "q2_cost_items.csv"), index=False, encoding="utf-8-sig")
    print(f"\n[输出] q2_precision_methods.csv / q2_penalty_mitigation.csv / q2_cost_items.csv")


if __name__ == "__main__":
    main()
