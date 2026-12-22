"""Hardware boundary experiment: K sweep on X=FO2 (the only failing subproblem) to pin the 8-bit limit.

Round 1 (full 104 vars): 0 legal solutions on all subproblems; round 2 (K=4): FO2 fails at DR=144.2 (>8 bits).
Sweeps K on FO2 to align DR <= 128 (8-bit feasible) with hardware correctness, pinpointing the DR boundary.
"""

from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dpcommon as C
from q2_qubo import build_qubo, ising_from_qubo, dynamic_range, N

warnings.filterwarnings("ignore")
OUT = C.OUT_DIR


def run(kw, T_full, elems, K, save_dir, sample_number=10):
    order = np.argsort(T_full.ravel())[:K]
    a_set = sorted({int(k // N) for k in order})
    b_set = sorted({int(k % N) for k in order})
    sub = T_full[np.ix_(a_set, b_set)]
    nA, nB = sub.shape
    kb = np.unravel_index(np.argmin(sub), sub.shape)
    Tobj = np.log1p(sub)
    Q, off = build_qubo(Tobj / Tobj.max(), 1.1)
    J, h = ising_from_qubo(Q)
    dr = dynamic_range(J, h)
    bits = int(np.ceil(np.log2(max(dr, 1.001)))) + 1

    im = kw.qubo_model_to_ising_model(kw.qubo_matrix_to_qubo_model(Q))
    mat8 = np.asarray(kw.adjust_ising_matrix_precision(np.asarray(im.get_matrix(), float)))
    opt = kw.cim.CIMOptimizer(task_name=f"dsh_fo2_K{K}", wait=True, interval=5,
                              task_mode="optimization", sample_number=sample_number)
    res = opt.solve(mat8)
    s = np.asarray(res, dtype=float)
    if s.ndim == 1:
        s = s[None, :]
    x = (s[:, :Q.shape[0]] + 1) / 2

    legal, recs = 0, []
    for row in x:
        xa, xb = row[:nA], row[nA:nA + nB]
        if xa.sum() != 1 or xb.sum() != 1:
            continue
        legal += 1
        ab = (int(np.argmax(xa)), int(np.argmax(xb)))
        recs.append(float(sub[ab[0], ab[1]]))
    best = min(recs) if recs else float("nan")
    hit = bool(recs) and abs(best - float(sub[kb])) < 1e-9
    print(f"  K={K:2d} 子表 {nA}×{nB} QUBO {Q.shape[0]:2d} 变量  DR={dr:8.2f} 需 {bits} 位  "
          f"合法 {legal:2d}/{len(x)}  真机最优 V̂={best:7.4f}  "
          f"子表最优 V̂={float(sub[kb]):7.4f}  命中={hit}")
    return {"K": K, "子表": f"{nA}x{nB}", "QUBO变量": Q.shape[0], "DR": dr,
            "需位数": bits, "样本": len(x), "合法one-hot": legal,
            "真机最优Vh": best, "子表最优Vh": float(sub[kb]), "命中": hit}


def main():
    import kaiwu as kw
    save_dir = os.path.join(OUT, "_cim")
    os.makedirs(save_dir, exist_ok=True)
    kw.common.CheckpointManager.save_dir = save_dir

    T = pd.read_csv(os.path.join(OUT, "q3_table_FO2.csv"), index_col=0)
    elems = list(T.index)
    T = T.to_numpy(float)
    print("X=FO2 的 K 扫描（真机）")
    rows = [run(kw, T, elems, K, save_dir) for K in (2, 3, 5, 6)]
    df = pd.DataFrame(rows)
    print("\n" + df.to_string(index=False))
    df.to_csv(os.path.join(OUT, "q6_cim_fo2_ksweep.csv"), index=False, encoding="utf-8-sig")
    print(f"\n[输出] {os.path.join(OUT, 'q6_cim_fo2_ksweep.csv')}")


if __name__ == "__main__":
    main()
