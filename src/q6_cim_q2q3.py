"""Solve Q2 and Q3 on CIM hardware (104-var two-block one-hot QUBO; Q3 by decomposition over X).

SPQC needs 8-bit integer Ising coeffs in [-128,127], so adjust_ising_matrix_precision is mandatory.
solve() returns (sample_number, n_spins) +/-1 spins; x=(s+1)/2, last spin is auxiliary (+1).
"""

from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dpcommon as C
from q2_qubo import build_qubo, ising_from_qubo, N

warnings.filterwarnings("ignore")
OUT = C.OUT_DIR
X3 = ["O3", "NO2", "FO2"]


def to_binary_samples(spins, n_var):
    """Convert a +/-1 spin matrix to a 0/1 variable matrix (drop the auxiliary bit)."""
    s = np.asarray(spins, dtype=float)
    if s.ndim == 1:
        s = s[None, :]
    x = (s[:, :n_var] + 1.0) / 2.0
    return x


def decode_onehot(x, nA, nB):
    xa, xb = x[:nA], x[nA:nA + nB]
    if xa.sum() != 1 or xb.sum() != 1:
        return None
    return int(np.argmax(xa)), int(np.argmax(xb))


def run_case(kw, T, elems, label, x_family, save_dir, sample_number=10):
    print("\n" + "=" * 92)
    print(f"提交真机：{label}")
    print("=" * 92)
    Q, off = build_qubo(T / T.max(), 5.0)
    model = kw.qubo_matrix_to_qubo_model(Q)
    im = kw.qubo_model_to_ising_model(model)
    mat = np.asarray(im.get_matrix(), dtype=float)
    n_spin = mat.shape[0]
    mat8 = np.asarray(kw.adjust_ising_matrix_precision(mat))
    nz0, nz1 = int((mat != 0).sum()), int((mat8 != 0).sum())
    print(f"  QUBO {Q.shape[0]} 变量 -> Ising {n_spin} 自旋（含 1 个辅助比特）")
    print(f"  8 位改精度：非零元 {nz0} -> {nz1}"
          f"（保留 {100*nz1/nz0:.1f}%），字面量范围 [{mat8.min():.0f}, {mat8.max():.0f}]")

    task = f"dsh_{label.replace(' ', '_').replace('=', '').replace(',', '')}"
    opt = kw.cim.CIMOptimizer(task_name=task, wait=True, interval=5,
                              task_mode="optimization", sample_number=sample_number)
    res = opt.solve(mat8)
    x = to_binary_samples(res, Q.shape[0])
    nA, nB = T.shape

    legal, recs = 0, []
    for row in x:
        ab = decode_onehot(row, nA, nB)
        if ab is None:
            continue
        legal += 1
        recs.append((ab, float(T[ab[0], ab[1]])))
    kb = np.unravel_index(np.argmin(T), T.shape)
    best_pred = (int(kb[0]), int(kb[1]))

    print(f"  真机返回 {len(x)} 个样本，其中合法 one-hot {legal} 个")
    if recs:
        recs.sort(key=lambda r: r[1])
        uniq = {}
        for ab, v in recs:
            uniq.setdefault(ab, []).append(v)
        print(f"  不同解 {len(uniq)} 个；按 V̂ 排序前 5：")
        for ab, vs in sorted(uniq.items(), key=lambda kv: min(kv[1]))[:5]:
            mark = " ★命中预测最优" if ab == best_pred else ""
            print(f"    X={x_family}  {elems[ab[0]]:3s}-{elems[ab[1]]:3s}  "
                  f"V̂={min(vs):8.4f}  ×{len(vs)}{mark}")
        best_ab, best_v = min(recs, key=lambda r: r[1])
        hit = best_ab == best_pred
        print(f"  真机最优解: {elems[best_ab[0]]}-{elems[best_ab[1]]}  V̂={best_v:.4f}")
        print(f"  预测最优解: {elems[best_pred[0]]}-{elems[best_pred[1]]}  "
              f"V̂={float(T[best_pred]):.4f}   是否命中: {hit}")
    else:
        print("  ⚠ 无合法 one-hot 解（8 位截断破坏了约束编码）")
        hit, best_v, best_ab = False, float("nan"), None

    return {"问题": label, "X": x_family, "样本数": len(x), "非法样本": len(x) - legal,
            "合法 one-hot": legal,
            "8位非零元保留率": nz1 / nz0,
            "真机最优": f"{elems[best_ab[0]]}-{elems[best_ab[1]]}" if best_ab else "无",
            "真机最优V̂": best_v,
            "预测最优": f"{elems[best_pred[0]]}-{elems[best_pred[1]]}",
            "命中预测最优": hit}


def main(sample_number=10):
    import kaiwu as kw

    save_dir = os.path.join(OUT, "_cim")
    os.makedirs(save_dir, exist_ok=True)
    kw.common.CheckpointManager.save_dir = save_dir

    # Q2 table
    T2 = pd.read_csv(os.path.join(OUT, "q2_table_NO2.csv"), index_col=0)
    elems = list(T2.index)
    rows = []
    rows.append(run_case(kw, T2.to_numpy(float), elems,
                         "Q2 NO2", "NO2", save_dir, sample_number))
    # three Q3 subproblems
    for x in X3:
        Tx = pd.read_csv(os.path.join(OUT, f"q3_table_{x}.csv"), index_col=0).to_numpy(float)
        rows.append(run_case(kw, Tx, elems, f"Q3 {x}", x, save_dir, sample_number))

    df = pd.DataFrame(rows)
    print("\n" + "=" * 92)
    print("真机结果汇总")
    print("=" * 92)
    print(df.to_string(index=False))
    df.to_csv(os.path.join(OUT, "q6_cim_results.csv"), index=False, encoding="utf-8-sig")
    print(f"\n[输出] {os.path.join(OUT, 'q6_cim_results.csv')}")


if __name__ == "__main__":
    main()
