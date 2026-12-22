"""Second hardware round: pre-screen + monotone reparam + minimal penalty for an 8-bit-feasible QUBO.

Round 1 showed the full 52x52 QUBO loses nonzero entries (10920 -> 5512) after 8-bit precision,
Q2 returns only 2/10 legal one-hot, and all 3 Q3 subproblems return 0 legal solutions.
Rebuilds the QUBO as: pre-screen K=4 -> log(1+V-hat) -> P=1.1*max (local DR=33~144, fits 8 bits).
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
X3 = ["O3", "NO2", "FO2"]


def to_binary_samples(spins, n_var):
    s = np.asarray(spins, dtype=float)
    if s.ndim == 1:
        s = s[None, :]
    return (s[:, :n_var] + 1.0) / 2.0


def run_case(kw, T_full, elems, label, x_family, save_dir, K=4, sample_number=10):
    order = np.argsort(T_full.ravel())[:K]
    a_set = sorted({int(k // N) for k in order})
    b_set = sorted({int(k % N) for k in order})
    sub = T_full[np.ix_(a_set, b_set)]
    nA, nB = sub.shape
    kb = np.unravel_index(np.argmin(sub), sub.shape)

    # Trio: log reparametrisation + minimal penalty coefficient
    Tobj = np.log1p(sub)
    Tn = Tobj / Tobj.max()
    Q, off = build_qubo(Tn, 1.1)
    J, h = ising_from_qubo(Q)
    dr = dynamic_range(J, h)

    print("\n" + "=" * 92)
    print(f"真机提交：{label}  （预筛 K={K} -> {nA}×{nB} = {nA*nB} 个候选）")
    print("=" * 92)
    print(f"  三件套：log(1+V̂) + P=1.1×max；QUBO {Q.shape[0]} 变量，DR={dr:.1f}"
          f"（需 {int(np.ceil(np.log2(max(dr,1.001))))+1} 位）")
    print(f"  子表内最优：{elems[a_set[kb[0]]]}-{elems[b_set[kb[1]]]}  "
          f"V̂={sub[kb]:.4f}")

    im = kw.qubo_model_to_ising_model(kw.qubo_matrix_to_qubo_model(Q))
    mat = np.asarray(im.get_matrix(), dtype=float)
    mat8 = np.asarray(kw.adjust_ising_matrix_precision(mat))
    print(f"  8 位改精度：非零元 {int((mat!=0).sum())} -> {int((mat8!=0).sum())}"
          f"（保留 {100*(mat8!=0).sum()/(mat!=0).sum():.1f}%），"
          f"范围 [{mat8.min():.0f}, {mat8.max():.0f}]")

    task = f"dsh_presel_{label.replace(' ', '_')}"
    opt = kw.cim.CIMOptimizer(task_name=task, wait=True, interval=5,
                              task_mode="optimization", sample_number=sample_number)
    res = opt.solve(mat8)
    x = to_binary_samples(res, Q.shape[0])

    legal, recs = 0, []
    for row in x:
        xa, xb = row[:nA], row[nA:nA + nB]
        if xa.sum() != 1 or xb.sum() != 1:
            continue
        legal += 1
        ab = (int(np.argmax(xa)), int(np.argmax(xb)))
        recs.append((ab, float(sub[ab[0], ab[1]])))

    print(f"  真机返回 {len(x)} 样本，合法 one-hot {legal} 个")
    if recs:
        uniq = {}
        for ab, v in recs:
            uniq.setdefault(ab, []).append(v)
        for ab, vs in sorted(uniq.items(), key=lambda kv: min(kv[1]))[:5]:
            mark = " ★命中" if ab == kb else ""
            print(f"    {elems[a_set[ab[0]]]:3s}-{elems[b_set[ab[1]]]:3s}  "
                  f"V̂={min(vs):8.4f}  ×{len(vs)}{mark}")
        best_ab, best_v = min(recs, key=lambda r: r[1])
        hit = best_ab == kb
        print(f"  真机最优 {elems[a_set[best_ab[0]]]}-{elems[b_set[best_ab[1]]]} "
              f"V̂={best_v:.4f}；子表最优 {elems[a_set[kb[0]]]}-{elems[b_set[kb[1]]]} "
              f"V̂={sub[kb]:.4f}   命中: {hit}")
    else:
        best_v, hit = float("nan"), False
        print("  ⚠ 仍无合法 one-hot 解")

    return {"问题": label, "X": x_family, "预筛K": K, "子表": f"{nA}x{nB}",
            "QUBO变量": Q.shape[0], "DR": dr, "样本数": len(x),
            "合法one-hot": legal, "真机最优V̂": best_v, "命中子表最优": hit}


def main(K=4, sample_number=10):
    import kaiwu as kw

    save_dir = os.path.join(OUT, "_cim")
    os.makedirs(save_dir, exist_ok=True)
    kw.common.CheckpointManager.save_dir = save_dir

    T2 = pd.read_csv(os.path.join(OUT, "q2_table_NO2.csv"), index_col=0)
    elems = list(T2.index)
    rows = [run_case(kw, T2.to_numpy(float), elems, "Q2 NO2", "NO2", save_dir, K, sample_number)]
    for x in X3:
        Tx = pd.read_csv(os.path.join(OUT, f"q3_table_{x}.csv"), index_col=0).to_numpy(float)
        rows.append(run_case(kw, Tx, elems, f"Q3 {x}", x, save_dir, K, sample_number))

    df = pd.DataFrame(rows)
    print("\n" + "=" * 92)
    print(f"真机第二轮汇总（三件套：预筛 K={K} + log + P=1.1×max）")
    print("=" * 92)
    print(df.to_string(index=False))
    df.to_csv(os.path.join(OUT, f"q6_cim_presel_K{K}.csv"), index=False, encoding="utf-8-sig")
    print(f"\n[输出] {os.path.join(OUT, f'q6_cim_presel_K{K}.csv')}")


if __name__ == "__main__":
    main()
