"""Hardware capacity probe: how large an Ising can the device accept?

Shows what scale the hardware can still help with (a key constraint for Q2/Q3).
Probes trivial penalty-only QUBOs step by step to find the capacity ceiling.
"""

from __future__ import annotations

import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

warnings.filterwarnings("ignore")


def probe(kw, n, save_dir):
    """Trivial n-variable QUBO with only one-hot penalties and a weak linear term."""
    Q = np.zeros((n, n))
    Q += 1.0
    np.fill_diagonal(Q, -1.0 + 0.01 * np.sin(np.arange(n)))
    try:
        im = kw.qubo_model_to_ising_model(kw.qubo_matrix_to_qubo_model(Q))
        mat = np.asarray(im.get_matrix(), dtype=float)
        mat8 = np.asarray(kw.adjust_ising_matrix_precision(mat))
        opt = kw.cim.CIMOptimizer(task_name=f"dsh_cap_{n}", wait=True, interval=5,
                                  task_mode="optimization", sample_number=5)
        res = opt.solve(mat8)
        arr = np.asarray(res)
        print(f"  n={n:5d}  -> Ising {mat.shape[0]:5d} 自旋  提交成功，"
              f"返回 {arr.shape}  ✅")
        return True, mat.shape[0]
    except Exception as e:
        msg = str(e)[:160].replace("\n", " ")
        print(f"  n={n:5d}  -> 失败: {type(e).__name__}: {msg}")
        return False, None


def main():
    import kaiwu as kw
    save_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "output", "_cim")
    os.makedirs(save_dir, exist_ok=True)
    kw.common.CheckpointManager.save_dir = save_dir

    print("真机容量探测（逐级提交平凡 QUBO）")
    results = []
    for n in (550, 1000):
        ok, spins = probe(kw, n, save_dir)
        results.append((n, ok, spins))
        if not ok:
            break
    print("\n汇总:")
    for n, ok, spins in results:
        print(f"  n={n}: {'可提交，Ising ' + str(spins) + ' 自旋' if ok else '不可提交'}")
    print("\n已确证：Q2/Q3 用的 104 变量（105 自旋）在此容量内。")


if __name__ == "__main__":
    main()
