"""Systematic tests of bit-quantization remedies.

Root cause: one-hot penalties make h_i ≈ 25P while cross-block target coupling is T/8, so DR ≈ 2e5 needs ~19 bits vs 8-bit hardware.
Three routes: shrink numerator (P, coefficient span), coarsen target / shrink problem, or trade bits for precision (official).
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


def truncate_pair(J, h, bits=8):
    hi = 2 ** (bits - 1) - 1
    m = max(float(np.abs(J).max()), float(np.abs(h).max()))
    if m == 0:
        return J.copy(), h.copy(), 1.0
    s = m / hi
    return np.round(J / s) * s, np.round(h / s) * s, s


def evaluate(T_real, T_obj, pen_c, label, elems=None):
    """Build QUBO on T_obj and evaluate 8-bit decision quality against T_real's true optimum.

    T_obj is what actually enters the QUBO (may be monotonically reparameterized);
    T_real marks the full-precision V-hat optimum cell.
    """
    nA, nB = T_obj.shape
    Tn = T_obj / T_obj.max()
    Q, off = build_qubo(Tn, pen_c)
    J, h = ising_from_qubo(Q)
    J8, h8, s = truncate_pair(J, h)
    E8 = ising_energies(J8, h8, nA, nB)
    Ef = ising_energies(J, h, nA, nB)
    kb = int(np.argmin(T_real.ravel()))     # true (non-reparameterized) V̂ optimum cell
    ki, kj = kb // nB, kb % nB
    lv = np.unique(np.round(E8.ravel(), 10))
    best8 = np.unravel_index(np.argmin(E8), E8.shape)
    pos = int(np.where(np.argsort(E8.ravel()) == kb)[0][0]) + 1
    return {
        "方案": label,
        "子表": f"{nA}×{nB}",
        "候选数": nA * nB,
        "目标系数内部DR": float(T_obj.max() / T_obj[T_obj > 0].min()),
        "全局DR": dynamic_range(J, h),
        "目标耦合字节": float(np.abs(J[:nA, nA:]).max() / s),
        "最细耦合字节": float(np.abs(J[:nA, nA:])[J[:nA, nA:] > 0].min() / s)
        if (J[:nA, nA:] > 0).any() else 0.0,
        "可分辨层数": len(lv),
        "8位最优是否=真最优": bool(best8 == (ki, kj)),
        "真最优格名次": pos,
        "全精度最优是否=真最优": bool(np.unravel_index(np.argmin(Ef), Ef.shape) == (ki, kj)),
    }


def main():
    df = pd.read_csv(os.path.join(OUT, "q2_table_NO2.csv"), index_col=0)
    elems = list(df.index)
    T = df.to_numpy(float)
    rows = []

    # ---------- baseline ----------
    rows.append(evaluate(T, T, 5.0, "① 基准：原目标 + P=5×max"))
    rows.append(evaluate(T, T, 1.1, "② 压缩分子：罚系数降到理论下限 1.1"))

    # ---------- (A) monotone reparam: compress coefficient span ----------
    # only argmin/top-k matter, so any strictly monotone g(T) can replace T
    T_log = np.log1p(T)
    rows.append(evaluate(T, T_log, 1.1, "③ 单调重参数化 log(1+T) + c=1.1"))
    rank = np.argsort(np.argsort(T.ravel())).reshape(T.shape).astype(float) + 1.0
    rows.append(evaluate(T, rank, 1.1, "④ 秩重参数化（等间距）+ c=1.1"))
    T_sqrt = np.sqrt(T)
    rows.append(evaluate(T, T_sqrt, 1.1, "⑤ 单调重参数化 √T + c=1.1"))

    # ---------- (B) shrink problem: candidate prescreening ----------
    order = np.argsort(T.ravel())
    for K in (64, 32, 16, 8):
        sel = order[:K]
        a_set = sorted({int(k // N) for k in sel})
        b_set = sorted({int(k % N) for k in sel})
        sub = T[np.ix_(a_set, b_set)]
        rows.append(evaluate(sub, np.log1p(sub), 1.1,
                             f"⑥ 预筛 K={K} + log + c=1.1"))

    tbl = pd.DataFrame(rows)

    # ---------- (C) official route: variable split / DR compression ----------
    import kaiwu as kw
    print("=" * 100)
    print("官方路线测试")
    print("=" * 100)
    extra = []
    # try var split on K=8 subtable (full table raises MemoryError)
    sel = order[:8]
    a_set = sorted({int(k // N) for k in sel})
    b_set = sorted({int(k % N) for k in sel})
    sub = T[np.ix_(a_set, b_set)]
    for tag, M in [("K=8 子表", sub), ("全表 52×52", T)]:
        Mm = M / M.max()
        Q, off = build_qubo(Mm, 5.0)
        J, h = ising_from_qubo(Q)
        n0 = Q.shape[0]
        # variable split
        try:
            r = kw.perform_precision_adaption_split(J)
            if isinstance(r, (tuple, list)) and len(r) >= 2:
                nv = int(np.asarray(r[0]).shape[0])
                extra.append({"方案": f"⑦ 变量拆分（{tag}）", "原变量": n0,
                              "拆分后变量": nv, "比特膨胀": nv / n0, "状态": "成功"})
                print(f"  变量拆分 {tag}: {n0} -> {nv} 变量（膨胀 {nv/n0:.2f}×）")
            else:
                print(f"  变量拆分 {tag}: 返回结构异常 {type(r)}")
        except MemoryError:
            extra.append({"方案": f"⑦ 变量拆分（{tag}）", "原变量": n0,
                          "拆分后变量": None, "比特膨胀": None, "状态": "MemoryError"})
            print(f"  变量拆分 {tag}: MemoryError（{n0} 变量下比特膨胀导致内存不可行）")
        except Exception as e:
            extra.append({"方案": f"⑦ 变量拆分（{tag}）", "原变量": n0,
                          "拆分后变量": None, "比特膨胀": None,
                          "状态": f"{type(e).__name__}"})
            print(f"  变量拆分 {tag}: {type(e).__name__}: {str(e)[:100]}")

        # dynamic range compression
        try:
            r = kw.perform_precision_adaption_mutate(J)
            mat = r[0] if isinstance(r, (tuple, list)) else r
            mat = np.asarray(mat, dtype=float)
            extra.append({"方案": f"⑧ 动态范围压缩（{tag}）", "原变量": n0,
                          "拆分后变量": mat.shape[0],
                          "比特膨胀": mat.shape[0] / n0, "状态": "成功"})
            print(f"  动态范围压缩 {tag}: {n0} -> {mat.shape[0]} 变量，"
                  f"新 DR={dynamic_range(mat, h):.1f}")
        except Exception as e:
            extra.append({"方案": f"⑧ 动态范围压缩（{tag}）", "原变量": n0,
                          "拆分后变量": None, "比特膨胀": None, "状态": f"{type(e).__name__}"})
            print(f"  动态范围压缩 {tag}: {type(e).__name__}: {str(e)[:100]}")

    # ---------- output ----------
    cols = ["方案", "子表", "候选数", "目标系数内部DR", "全局DR", "目标耦合字节",
            "最细耦合字节", "可分辨层数", "8位最优是否=真最优", "真最优格名次"]
    print("\n" + "=" * 100)
    print("各方案在 8 位格点上的决策质量（真最优格 = V̂ 的穷举最小格）")
    print("=" * 100)
    print(tbl[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n" + "=" * 100)
    print("官方路线（用比特换精度）")
    print("=" * 100)
    if extra:
        print(pd.DataFrame(extra).to_string(index=False))

    tbl[cols].to_csv(os.path.join(OUT, "q2_quantization_solutions.csv"),
                     index=False, encoding="utf-8-sig")
    if extra:
        pd.DataFrame(extra).to_csv(os.path.join(OUT, "q2_official_precision_routes.csv"),
                                   index=False, encoding="utf-8-sig")

    # ---------- combined: log + min penalty + prescreen + official compression ----------
    print("\n" + "=" * 100)
    print("组合方案：log 重参数化 + c=1.1 + 预筛，再叠官方动态范围压缩")
    print("=" * 100)
    combo = []
    for K in (16, 8, 4):
        sel = order[:K]
        a_set = sorted({int(k // N) for k in sel})
        b_set = sorted({int(k % N) for k in sel})
        sub = T[np.ix_(a_set, b_set)]
        To = np.log1p(sub)
        Tn = To / To.max()
        Q, off = build_qubo(Tn, 1.1)
        J, h = ising_from_qubo(Q)
        nA, nB = sub.shape
        kb = int(np.argmin(sub.ravel()))
        J8, h8, s = truncate_pair(J, h)
        E8 = ising_energies(J8, h8, nA, nB)
        dr = dynamic_range(J, h)
        bits = int(np.ceil(np.log2(max(dr, 1.001)))) + 1
        hit = bool(np.unravel_index(np.argmin(E8), E8.shape) == (kb // nB, kb % nB))
        pos = int(np.where(np.argsort(E8.ravel()) == kb)[0][0]) + 1
        nlayer = len(np.unique(np.round(E8.ravel(), 10)))
        combo.append({"配置": f"K={K} log+c=1.1", "变量": Q.shape[0], "全局DR": dr,
                      "需位数": bits, "目标耦合字节": float(np.abs(J[:nA, nA:]).max() / s),
                      "可分辨层数": nlayer, "8位命中": hit, "真最优名次": pos})
        print(f"  K={K:2d}  log+c=1.1       变量 {Q.shape[0]:3d}  DR={dr:8.1f} "
              f"需 {bits:2d} 位  层数 {nlayer:3d}  命中={hit}  名次={pos}")
        try:
            r = kw.perform_precision_adaption_mutate(J)
            mat = np.asarray(r[0] if isinstance(r, (tuple, list)) else r, dtype=float)
            # compressed matrix dims may change; only report coefficient range
            vals = mat[mat != 0]
            dr2 = float(np.abs(vals).max() / np.abs(vals).min()) if vals.size and np.abs(vals).min() > 0 else float("inf")
            print(f"        + 官方动态范围压缩 -> 变量 {mat.shape[0]:3d}，"
                  f"矩阵内部 DR={dr2:.1f}（需 {int(np.ceil(np.log2(max(dr2, 1.001)))) + 1} 位）")
            combo.append({"配置": f"K={K} log+c=1.1+官方压缩", "变量": mat.shape[0],
                          "全局DR": dr2, "需位数": int(np.ceil(np.log2(max(dr2, 1.001)))) + 1,
                          "目标耦合字节": None, "可分辨层数": None, "8位命中": None,
                          "真最优名次": None})
        except Exception as e:
            print(f"        + 官方动态范围压缩失败: {type(e).__name__}")

    pd.DataFrame(combo).to_csv(os.path.join(OUT, "q2_quantization_combo.csv"),
                               index=False, encoding="utf-8-sig")
    print(f"\n[输出] q2_quantization_solutions.csv / q2_quantization_combo.csv")


if __name__ == "__main__":
    main()
