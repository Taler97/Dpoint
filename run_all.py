"""Stage runner for the support package.

Usage
-----
    python run_all.py                # all stages: q1 q2 q3 exp
    python run_all.py q1 q2          # selected stages

Stages
------
    q1   final Q1 model and holdout predictions
    q2   QUBO table, encodings, quantisation and hybrid review
    q3   three-X decomposition, quantisation, pools and seen-label bias
    exp  process experiments, ablations and paper figures
    sc   data self-checks (optional)

Place the official CSVs in ./data/ first (see README).
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
EXP = os.path.join(ROOT, "experiments")
OUT = os.path.join(ROOT, "output")

STAGES = {
    "q1": ["q1f", "q1f_submit"],
    "q2": ["q2_qubo", "q2_encoding", "q2_quantize", "q2_hybrid"],
    "q3": ["q3", "q3_quantize", "q3_pools", "q2q3_seen_labels"],
    "exp": ["process_experiments", "process_experiments_models", "process_experiments_e2b",
            "process_experiments_e3c", "q1f_blend_recheck_oof", "q1f_static_pipeline",
            "make_paper_figures"],
    "sc": ["selfcheck23"],
}
EXTRA_ARGS = {
    "q1f_submit": ["--backbone", "gbdt", "--features", "oof", "--agg", "mix",
                   "--n-mc", "1500", "--out", "q1f_oof_holdout_predictions.csv",
                   "--save-model", "output/q1f_final.pkl"],
}


def script_path(name: str) -> str | None:
    for base in (SRC, EXP):
        path = os.path.join(base, name + ".py")
        if os.path.exists(path):
            return path
    return None


def run(name: str) -> bool:
    path = script_path(name)
    if path is None:
        print(f"    SKIP {name}.py (not in package)")
        return False
    os.makedirs(OUT, exist_ok=True)
    log_path = os.path.join(OUT, name + "_log.txt")
    t0 = time.time()
    print(f"\n>>> {name}.py ...", flush=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    proc = subprocess.run([sys.executable, path] + EXTRA_ARGS.get(name, []),
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env=env, cwd=ROOT)
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(proc.stdout)
        if proc.stderr:
            f.write("\n[stderr]\n" + proc.stderr)
    ok = proc.returncode == 0
    print(f"    {'OK ' if ok else 'FAIL'} {time.time() - t0:6.1f}s -> {log_path}", flush=True)
    return ok


def main() -> int:
    stages = [a.lower() for a in sys.argv[1:]] or ["q1", "q2", "q3", "exp"]
    bad = [s for s in stages if s not in STAGES]
    if bad:
        print(f"unknown stage {bad}; choose from {list(STAGES)}")
        return 2
    failed = []
    for stage in stages:
        for name in STAGES[stage]:
            if not run(name):
                failed.append(name)
    print(f"failed: {failed if failed else 'none'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
