"""Hardware smoke test: validate the CIM path and return format with a 4-variable QUBO.

Submits 1 job only, to check license coverage, the QUBO -> IsingModel -> 8-bit matrix -> CIMOptimizer.solve path, and the return format.
"""

from __future__ import annotations

import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

warnings.filterwarnings("ignore")


def main():
    import kaiwu as kw

    # CIMOptimizer needs a save dir (else it errors "The save directory is required")
    save_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "output", "_cim")
    os.makedirs(save_dir, exist_ok=True)
    kw.common.CheckpointManager.save_dir = save_dir
    print(f"CheckpointManager.save_dir = {save_dir}")

    # Small QUBO with a known answer: min x0 + 2x1 + 3x2 + 4x3 - 5*x0*x1
    # Expected optimum: x0=x1=1, x2=x3=0 -> 1+2-5 = -2
    Q = np.diag([1.0, 2.0, 3.0, 4.0])
    Q[0, 1] = -5.0
    Q[1, 0] = -5.0
    print("测试 QUBO (4 变量):")
    print(Q)
    print("手算最优: x=(1,1,0,0) 能量 = 1+2-5 = -2")

    model = kw.qubo_matrix_to_qubo_model(Q)
    im = kw.qubo_model_to_ising_model(model)
    mat = np.asarray(im.get_matrix(), dtype=float)
    vars_map = im.get_variables()
    print(f"\nIsing 矩阵 {mat.shape}，变量映射 {len(vars_map)} 项: {dict(list(vars_map.items())[:6])}")

    mat8 = np.asarray(kw.adjust_ising_matrix_precision(mat))
    print(f"8 位整数矩阵: range [{mat8.min()}, {mat8.max()}]，非零 {int((mat8 != 0).sum())}")

    print("\n提交到 CIM 真机 …")
    opt = kw.cim.CIMOptimizer(task_name="dsh_q2_smoke", task_mode="optimization",
                              sample_number=10)
    res = opt.solve(mat8)
    print(f"返回类型: {type(res)}")
    if isinstance(res, (tuple, list)):
        print(f"  长度 {len(res)}")
        for i, r in enumerate(res):
            print(f"  [{i}] {type(r).__name__}: {str(r)[:300]}")
    else:
        print(f"  内容: {str(res)[:600]}")


if __name__ == "__main__":
    main()
