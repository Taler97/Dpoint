"""Oxidation states and electronic-structure degrees of freedom.

Multivalency, accessible d configurations and charge neutrality (q_A+q_B=+6)
are key free variables; ionic d count: d_ionic(q)=max(0, d_free-max(0, q-s_free)).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# elem -> (d_free, s_free, [accessible oxidation states])
OX_DATA = {
    # s block (no d electrons)
    "Li": (0, 0, [1]), "Na": (0, 0, [1]), "K": (0, 0, [1]),
    "Rb": (0, 0, [1]), "Cs": (0, 0, [1]),
    "Be": (0, 0, [2]), "Mg": (0, 0, [2]), "Ca": (0, 0, [2]),
    "Sr": (0, 0, [2]), "Ba": (0, 0, [2]),
    # p block (with d10 core)
    "B": (0, 0, [3]), "Al": (0, 0, [3]), "Si": (0, 0, [4]),
    "Ga": (10, 3, [3]), "In": (10, 3, [3]), "Tl": (10, 3, [1, 3]),
    "Ge": (10, 4, [2, 4]), "Sn": (10, 4, [2, 4]), "Pb": (10, 4, [2, 4]),
    "As": (10, 5, [3, 5]), "Sb": (10, 5, [3, 5]), "Bi": (10, 5, [3, 5]),
    "Te": (10, 6, [4, 6]),
    # 3d transition
    "Sc": (1, 2, [3]), "Ti": (2, 2, [3, 4]), "V": (3, 2, [3, 4, 5]),
    "Cr": (5, 1, [3, 6]), "Mn": (5, 2, [2, 3, 4]), "Fe": (6, 2, [2, 3]),
    "Co": (7, 2, [2, 3]), "Ni": (8, 2, [2, 3]), "Cu": (10, 1, [1, 2]),
    "Zn": (10, 2, [2]),
    # 4d transition
    "Y": (1, 2, [3]), "Zr": (2, 2, [4]), "Nb": (4, 1, [3, 5]),
    "Mo": (5, 1, [4, 6]), "Ru": (7, 1, [3, 4]), "Rh": (8, 1, [3]),
    "Pd": (10, 0, [2, 4]), "Ag": (10, 1, [1]), "Cd": (10, 2, [2]),
    # 5d transition
    "La": (1, 2, [3]), "Hf": (2, 2, [4]), "Ta": (3, 2, [5]),
    "W": (4, 2, [4, 6]), "Re": (5, 2, [4, 6]), "Os": (6, 2, [4]),
    "Ir": (7, 2, [3, 4]), "Pt": (9, 1, [2, 4]), "Au": (10, 1, [1, 3]),
    "Hg": (10, 2, [2]),
}

# Charge neutrality for ABO3 perovskites: q_A + q_B = +6 (three O2-).
CHARGE_TARGET = 6.0

# Total charge of each X anion group (from O2-/N3-/F-/S2-).
# Neutrality requires q_A + q_B = -Q_X, so required cation charge varies by X.
X_ANION_CHARGE = {
    "O3": -6.0,    # 3 O2-
    "NO2": -7.0,   # N3- + 2 O2-
    "FO2": -5.0,   # F- + 2 O2-
    "N2O": -8.0,   # 2 N3- + O2-
    "N3": -9.0,    # 3 N3-
    "O2S": -6.0,   # 2 O2- + S2-
    "FNO": -6.0,   # F- + N3- + O2-
}


def d_ionic(d_free: int, s_free: int, q: int) -> int:
    """Ionic d electron count.

    Lose valence s,p electrons first, then (n-1)d; `s_free` counts all valence
    non-d electrons (ns+np), else Ga3+/As5+ would be miscounted.
    """
    return int(max(0, d_free - max(0, q - s_free)))


def element_ox_features() -> pd.DataFrame:
    """Per-element multivalency / accessible-d-config features."""
    rows = []
    for sym, (d_free, s_free, ox) in OX_DATA.items():
        ds = [d_ionic(d_free, s_free, q) for q in ox]
        d0 = any(d == 0 for d in ds)
        d10 = any(d == 10 for d in ds)
        dpart = any(1 <= d <= 9 for d in ds)
        rows.append({
            "elem": sym,
            "n_ox": float(len(ox)),
            "ox_min": float(min(ox)),
            "ox_max": float(max(ox)),
            "ox_span": float(max(ox) - min(ox)),
            "d_min": float(min(ds)),
            "d_max": float(max(ds)),
            "d_span": float(max(ds) - min(ds)),
            "d0_access": float(d0),
            "d10_access": float(d10),
            "dpart_access": float(dpart),
            # both d0 and partial achievable: mixed valence / metallization risk
            "mixed_valence": float(d0 and dpart),
            "closest_d0_ox": float(min(q for q, d in zip(ox, ds) if d == 0)) if d0 else np.nan,
        })
    return pd.DataFrame(rows).set_index("elem")


def pair_ox_features(df: pd.DataFrame, elem_ox: pd.DataFrame) -> pd.DataFrame:
    """Composition-level valence matching and d-config features (X-aware neutrality)."""
    A = df["A"].to_numpy()
    B = df["B"].to_numpy()
    XS = df["X"].to_numpy() if "X" in df.columns else np.array(["O3"] * len(df))
    n = len(df)
    out = {
        "cb_dist": np.zeros(n),        # deviation from global +6 baseline
        "cb_feasible": np.zeros(n),
        "cb_dist_x": np.zeros(n),      # deviation from this X family's required charge (key)
        "cb_feasible_x": np.zeros(n),  # whether an exact charge-balanced pair exists for this X
        "qA_best": np.zeros(n),
        "qB_best": np.zeros(n),
        "d_pair_min": np.zeros(n),
        "d_pair_max": np.zeros(n),
        "d_at_best": np.zeros(n),      # total A+B d electrons at the best pair
        "both_dpart": np.zeros(n),
        "both_d0": np.zeros(n),
        "d_total_span": np.zeros(n),
        "n_combo": np.zeros(n),
    }
    cache = {}
    for i in range(n):
        x = XS[i]
        req = -X_ANION_CHARGE.get(x, -6.0)   # required q_A + q_B
        key = (A[i], B[i], x)
        if key not in cache:
            da, sa, oa = OX_DATA[A[i]]
            db, sb, ob = OX_DATA[B[i]]
            best = None
            best_x = None
            n_exact = 0
            dns = []
            for qa in oa:
                for qb in ob:
                    dn = d_ionic(da, sa, qa) + d_ionic(db, sb, qb)
                    dns.append(dn)
                    dist = abs(qa + qb - CHARGE_TARGET)
                    dist_x = abs(qa + qb - req)
                    if dist_x == 0:
                        n_exact += 1
                    if best is None or dist < best[0]:
                        best = (dist, qa, qb, dn)
                    if best_x is None or dist_x < best_x[0]:
                        best_x = (dist_x, qa, qb, dn)
            cache[key] = (best, best_x, n_exact, min(dns), max(dns),
                          len(oa) * len(ob))
        best, best_x, n_exact, dmin, dmax, ncomb = cache[key]
        ea = elem_ox.loc[A[i]]
        eb = elem_ox.loc[B[i]]
        out["cb_dist"][i] = best[0]
        out["cb_feasible"][i] = 1.0 if abs(best[0]) < 1e-9 else 0.0
        out["cb_dist_x"][i] = best_x[0]
        out["cb_feasible_x"][i] = 1.0 if n_exact > 0 else 0.0
        out["qA_best"][i] = best_x[1]
        out["qB_best"][i] = best_x[2]
        out["d_pair_min"][i] = dmin
        out["d_pair_max"][i] = dmax
        out["d_at_best"][i] = best_x[3]
        out["both_dpart"][i] = ea["dpart_access"] * eb["dpart_access"]
        out["both_d0"][i] = ea["d0_access"] * eb["d0_access"]
        out["d_total_span"][i] = (ea["d_max"] + eb["d_max"]) - (ea["d_min"] + eb["d_min"])
        out["n_combo"][i] = float(ncomb)
    return pd.DataFrame(out, index=df.index)


# column lists for feature building (toggle a whole block for ablation)
OX_SITE_COLS = {"n_ox", "ox_min", "ox_max", "ox_span", "d_min", "d_max", "d_span",
                "d0_access", "d10_access", "dpart_access", "mixed_valence", "closest_d0_ox"}
OX_PAIR_COLS = {"cb_dist", "cb_feasible", "cb_dist_x", "cb_feasible_x", "qA_best", "qB_best",
                "d_pair_min", "d_pair_max", "d_at_best", "both_dpart", "both_d0",
                "d_total_span", "n_combo"}
