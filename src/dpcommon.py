"""Dpoint — shared module.

Data loading, V recomputation, element descriptors, target-encoded features.
All features derive from composition identity only (test 04 has no physics).
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

import valence as V

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DATA_LOCAL = os.path.join(_ROOT, "data")
DATA_DIR = os.environ.get("DPOINT_DATA_DIR", _DATA_LOCAL)
OUT_DIR = os.environ.get("DPOINT_OUT_DIR", os.path.join(_ROOT, "output"))
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Feature block switches; keep consistent between encoder fit and feature build.
# ---------------------------------------------------------------------------
USE_OX = True          # oxidation state / electronic-structure features
USE_EXTRA_ENC = True   # include fermi_level / fermi_width / gap_is_direct in encoding

# Out-of-fold element target encoding (avoids each train row seeing its own label).
# ---------------------------------------------------------------------------
# In-sample encoding gave train AUC 1.0000 vs 0.9150 on 03; OOF fixes it.
# Train rows use stats excluding their fold; prediction rows use full stats.
# See build_features_oof.
USE_OOF_ENC = True
OOF_SPLITS = 4

X_FAMILIES = ["O3", "NO2", "FO2", "N2O", "N3", "O2S", "FNO"]

# ----------------------------------------------------------------------------
# 1 target V
# ----------------------------------------------------------------------------
# Each term v = [max(0, deviation/0.5)]^2; cbm derived from vbm-gap.
E_FORM_MAX, GAP_LO, GAP_HI, VBM_MIN, CBM_MAX, SCALE = 0.21, 1.4, 3.1, 5.73, 4.50, 0.5


def _sq(dev: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, dev / SCALE) ** 2


def compute_V(e_form, gap, vbm, cbm=None) -> np.ndarray:
    """Recompute V per problem definition; cbm defaults to vbm-gap."""
    e_form = np.asarray(e_form, dtype=float)
    gap = np.asarray(gap, dtype=float)
    vbm = np.asarray(vbm, dtype=float)
    cbm = vbm - gap if cbm is None else np.asarray(cbm, dtype=float)
    return (
        _sq(e_form - E_FORM_MAX)
        + _sq(GAP_LO - gap)
        + _sq(gap - GAP_HI)
        + _sq(VBM_MIN - vbm)
        + _sq(cbm - CBM_MAX)
    )


def v_terms(e_form, gap, vbm):
    """Return the 5 individual penalty terms for attribution."""
    cbm = np.asarray(vbm, dtype=float) - np.asarray(gap, dtype=float)
    return {
        "v_form": _sq(np.asarray(e_form) - E_FORM_MAX),
        "v_gap_low": _sq(GAP_LO - np.asarray(gap)),
        "v_gap_high": _sq(np.asarray(gap) - GAP_HI),
        "v_vbm": _sq(VBM_MIN - np.asarray(vbm)),
        "v_cbm": _sq(cbm - CBM_MAX),
    }


# ----------------------------------------------------------------------------
# 2 data loading
# ----------------------------------------------------------------------------
_FILES = {
    "train": "02_castelli_train.csv",
    "val": "03_castelli_val.csv",
    "holdout": "04_castelli_test_holdout.csv",
    "no_physics": "06_castelli_no_physics.csv",
    "q2_pool": "07_castelli_q2_pool.csv",
    "q3_pool": "08_castelli_q3_pool.csv",
    "q2_blind": "11_castelli_q2_pool_blind.csv",
    "q3_blind": "12_castelli_q3_pool_blind.csv",
}


def load(name: str) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(DATA_DIR, _FILES[name]))
    df["pair"] = df["A"] + "-" + df["B"]
    return df


def load_labeled() -> pd.DataFrame:
    """02 ∪ 03 with physics and V."""
    return pd.concat([load("train"), load("val")], ignore_index=True)


# ----------------------------------------------------------------------------
# 3 periodic-table static descriptors (52 elements)
# ----------------------------------------------------------------------------
# Fields: Z, group (lanthanides=0), period, block s/p/d/f,
#         en (Pauling), r_cov/r_ion6 (pm), ve (valence electrons).
_ELEM_RAW = {
    #        Z   group period block  en    r_cov  r_ion6  ve
    "Ag": (47, 11, 5, "d", 1.93, 145, 115, 11),
    "Al": (13, 13, 3, "p", 1.61, 121, 54, 3),
    "As": (33, 15, 4, "p", 2.18, 119, 58, 5),
    "Au": (79, 11, 6, "d", 2.54, 136, 137, 11),
    "B": (5, 13, 2, "p", 2.04, 84, 27, 3),
    "Ba": (56, 2, 6, "s", 0.89, 215, 161, 2),
    "Be": (4, 2, 2, "s", 1.57, 96, 45, 2),
    "Bi": (83, 15, 6, "p", 2.02, 148, 103, 5),
    "Ca": (20, 2, 4, "s", 1.00, 176, 112, 2),
    "Cd": (56 - 8, 12, 5, "d", 1.69, 144, 95, 12),
    "Co": (27, 9, 4, "d", 1.88, 126, 75, 9),
    "Cr": (24, 6, 4, "d", 1.66, 139, 62, 6),
    "Cs": (55, 1, 6, "s", 0.79, 244, 174, 1),
    "Cu": (29, 11, 4, "d", 1.90, 132, 73, 11),
    "Fe": (26, 8, 4, "d", 1.83, 132, 65, 8),
    "Ga": (31, 13, 4, "p", 1.81, 122, 62, 3),
    "Ge": (32, 14, 4, "p", 2.01, 120, 53, 4),
    "Hf": (72, 4, 6, "d", 1.30, 175, 71, 4),
    "Hg": (80, 12, 6, "d", 2.00, 151, 119, 12),
    "In": (49, 13, 5, "p", 1.78, 142, 80, 3),
    "Ir": (77, 9, 6, "d", 2.20, 141, 68, 9),
    "K": (19, 1, 4, "s", 0.82, 227, 151, 1),
    "La": (57, 0, 6, "f", 1.10, 207, 117, 3),
    "Li": (3, 1, 2, "s", 0.98, 128, 76, 1),
    "Mg": (12, 2, 3, "s", 1.31, 141, 72, 2),
    "Mn": (25, 7, 4, "d", 1.55, 139, 67, 7),
    "Mo": (42, 6, 5, "d", 2.16, 154, 69, 6),
    "Na": (11, 1, 3, "s", 0.93, 166, 102, 1),
    "Nb": (41, 5, 5, "d", 1.60, 164, 72, 5),
    "Ni": (28, 10, 4, "d", 1.91, 124, 69, 10),
    "Os": (76, 8, 6, "d", 2.20, 141, 63, 8),
    "Pb": (82, 14, 6, "p", 2.33, 146, 119, 4),
    "Pd": (46, 10, 5, "d", 2.20, 139, 86, 10),
    "Pt": (78, 10, 6, "d", 2.28, 136, 80, 10),
    "Rb": (37, 1, 5, "s", 0.82, 248, 160, 1),
    "Re": (75, 7, 6, "d", 1.90, 159, 63, 7),
    "Rh": (45, 9, 5, "d", 2.28, 142, 67, 9),
    "Ru": (44, 8, 5, "d", 2.20, 146, 62, 8),
    "Sb": (51, 15, 5, "p", 2.05, 138, 76, 5),
    "Sc": (21, 3, 4, "d", 1.36, 170, 75, 3),
    "Si": (14, 14, 3, "p", 1.90, 111, 40, 4),
    "Sn": (50, 14, 5, "p", 1.96, 139, 69, 4),
    "Sr": (38, 2, 5, "s", 0.95, 195, 132, 2),
    "Ta": (73, 5, 6, "d", 1.50, 170, 64, 5),
    "Te": (52, 16, 5, "p", 2.10, 138, 97, 6),
    "Ti": (22, 4, 4, "d", 1.54, 160, 61, 4),
    "Tl": (81, 13, 6, "p", 1.62, 145, 150, 3),
    "V": (23, 5, 4, "d", 1.63, 153, 64, 5),
    "W": (74, 6, 6, "d", 2.36, 162, 66, 6),
    "Y": (39, 3, 5, "d", 1.22, 190, 101, 3),
    "Zn": (30, 12, 4, "d", 1.65, 122, 74, 12),
    "Zr": (40, 4, 5, "d", 1.33, 175, 72, 4),
}

_PROP_COLS = ["Z", "group", "period", "en", "r_cov", "r_ion6", "ve"]

# ----------------------------------------------------------------------------
# 3b electronic-structure priors for the metal vs semiconductor split.
# ----------------------------------------------------------------------------
# B-site d configuration is the leading factor: d0/d10 -> wide gap,
# d1-d9 partially filled -> often metallic/narrow. Closed-shell A site favors
# wide gaps. Values are trends at common perovskite valences (approximate).
_ELEC = {
    #           d_class  ox_common  ng_core  lone_pair
    "Li": (0, 1, 1, 0), "Na": (0, 1, 1, 0), "K": (0, 1, 1, 0),
    "Rb": (0, 1, 1, 0), "Cs": (0, 1, 1, 0),
    "Be": (0, 2, 1, 0), "Mg": (0, 2, 1, 0), "Ca": (0, 2, 1, 0),
    "Sr": (0, 2, 1, 0), "Ba": (0, 2, 1, 0),
    "B": (0, 3, 1, 0), "Al": (0, 3, 1, 0), "Si": (0, 4, 1, 0),
    "Ga": (10, 3, 0, 0), "In": (10, 3, 0, 0), "Tl": (10, 3, 0, 1),
    "Ge": (10, 4, 0, 0), "Sn": (10, 4, 0, 1), "Pb": (10, 4, 0, 1),
    "As": (10, 3, 0, 0), "Sb": (10, 3, 0, 1), "Bi": (10, 3, 0, 1),
    "Te": (10, 4, 0, 0),
    "Sc": (0, 3, 0, 0), "Y": (0, 3, 0, 0), "La": (0, 3, 0, 0),
    "Ti": (0, 4, 0, 0), "Zr": (0, 4, 0, 0), "Hf": (0, 4, 0, 0),
    "Nb": (0, 5, 0, 0), "Ta": (0, 5, 0, 0),
    "Mo": (0, 6, 0, 0), "W": (0, 6, 0, 0),
    "V": (0, 5, 0, 0),
    "Cr": (3, 3, 0, 0), "Mn": (5, 2, 0, 0), "Fe": (5, 3, 0, 0),
    "Co": (7, 2, 0, 0), "Ni": (8, 2, 0, 0), "Cu": (9, 2, 0, 0),
    "Zn": (10, 2, 0, 0), "Cd": (10, 2, 0, 0), "Hg": (10, 2, 0, 0),
    "Ru": (4, 4, 0, 0), "Rh": (6, 3, 0, 0), "Pd": (8, 2, 0, 0),
    "Ag": (10, 1, 0, 0), "Re": (3, 4, 0, 0), "Os": (4, 4, 0, 0),
    "Ir": (6, 3, 0, 0), "Pt": (8, 2, 0, 0), "Au": (10, 1, 0, 0),
}


def element_table() -> pd.DataFrame:
    """52-element static descriptors (incl. electronic priors)."""
    rows = []
    for sym, (z, grp, per, blk, en, rcov, rion, ve) in _ELEM_RAW.items():
        d_class, ox, ng, lp = _ELEC[sym]
        rows.append(
            {
                "elem": sym,
                "Z": z,
                "group": grp,
                "period": per,
                "en": en,
                "r_cov": rcov,
                "r_ion6": rion,
                "ve": ve,
                "is_s": float(blk == "s"),
                "is_p": float(blk == "p"),
                "is_d": float(blk == "d"),
                "is_f": float(blk == "f"),
                "is_alkali": float(grp == 1),
                "is_alkaline": float(grp == 2),
                "is_earlyTM": float(grp in (3, 4, 5)),
                "is_d10": float(grp in (10, 11, 12)),
                "is_pnic": float(grp == 15),
                "is_chalc": float(grp == 16),
                "d_electrons": np.where(grp >= 3, np.clip(ve - (grp - 18 if grp > 2 else 0), 0, 10), 0.0),
                # ---- electronic-structure priors ----
                "d_ionic": float(d_class),
                "ox_common": float(ox),
                "ng_core": float(ng),
                "lone_pair": float(lp),
                "is_cfg_d0": float(d_class == 0),
                "is_cfg_d10": float(d_class == 10),
                "is_cfg_dpartial": float(1 <= d_class <= 9),
                # high EN + partially filled d: most prone to metallization
                "metallicity_risk": float((1 <= d_class <= 9)) * float(en),
            }
        )
    lat = pd.DataFrame(rows).set_index("elem")
    # oxidation-state flexibility: multivalency, accessible d configs
    if USE_OX:
        lat = lat.join(V.element_ox_features())
    return lat


# X-site anion group effective radii (Å, rough, for tolerance factor)
_X_RADIUS = {"O3": 1.40, "NO2": 1.40, "FO2": 1.33, "N2O": 1.46, "N3": 1.46, "O2S": 1.55, "FNO": 1.37}


# ----------------------------------------------------------------------------
# 4 element-level target-encoding stats (learned from train only).
# ----------------------------------------------------------------------------
# Element pool is shared across splits, so element stats transfer to unseen pairs.
_ENC_BASE = ["e_form", "gap", "vbm", "cbm", "a_lat", "mu_b"]
# Electronic observables: Fermi level position/width, direct-gap flag.
# fermi_level correlates with V at -0.31 (second only to e_form).
_ENC_EXTRA = ["fermi_level", "fermi_width", "gap_is_direct"]


def enc_targets():
    """Currently enabled target-encoding fields."""
    return list(_ENC_BASE) + (list(_ENC_EXTRA) if USE_EXTRA_ENC else [])


def xcond_targets():
    """Fields for X-conditional encoding (informative few, keeps column count small)."""
    base = ["e_form", "vbm", "gap"]
    extra = ["fermi_level"] if USE_EXTRA_ENC else []
    return base + extra


def _agg_stats(df: pd.DataFrame, site_col: str) -> pd.DataFrame:
    """Aggregate stats per element; DataFrame indexed by element symbol."""
    g = df.groupby(site_col)
    out = pd.DataFrame(index=g.size().index)
    for t in enc_targets():
        out[f"{t}_mean"] = g[t].mean()
        out[f"{t}_std"] = g[t].std()
    out["nonmet_rate"] = g["gap"].apply(lambda s: float((s > 0).mean()))
    out["gap_pos_mean"] = g["gap"].apply(lambda s: float(s[s > 0].mean()) if (s > 0).any() else 0.0)
    out["n_site"] = g.size().astype(float)
    return out


def _xcond_stats(df: pd.DataFrame, site_col: str) -> pd.DataFrame:
    """Element x X-family conditional stats (MultiIndex(elem, X)).

    Splitting element behavior by X family improves transfer to unseen pairs.
    """
    g = df.groupby([site_col, "X"])
    out = pd.DataFrame(index=g.size().index)
    for t in xcond_targets():
        out[f"{t}_mean"] = g[t].mean()
    out["nonmet_rate"] = g["gap"].apply(lambda s: float((s > 0).mean()))
    out["n_site"] = g.size().astype(float)
    return out


def fit_encoders(train: pd.DataFrame) -> dict:
    """Fit element-level target encoders (incl. X-conditional) on train."""
    enc = {
        "A": _agg_stats(train, "A"),
        "B": _agg_stats(train, "B"),
        "A_x": _xcond_stats(train, "A"),
        "B_x": _xcond_stats(train, "B"),
        "global": {t: float(train[t].mean()) for t in enc_targets()},
        "x_stats": train.groupby("X")[enc_targets()].mean(),
    }
    return enc


def _attach_xcond(df: pd.DataFrame, enc: dict, role: str) -> pd.DataFrame:
    """Attach (element, X) conditional stats."""
    stats = enc[f"{role}_x"]
    idx = pd.MultiIndex.from_arrays([df[role].to_numpy(), df["X"].to_numpy()])
    joined = stats.reindex(idx)
    out = pd.DataFrame(index=df.index)
    g = enc["global"]
    for c in stats.columns:
        if c == "n_site":
            out[f"{role}x_n"] = joined[c].to_numpy()
            out[f"{role}x_n"] = out[f"{role}x_n"].fillna(0.0)
            continue
        fill = 0.0
        base = c[:-5] if c.endswith("_mean") else None
        if base and base in g:
            fill = g[base]
        out[f"{role}x_{c}"] = joined[c].to_numpy()
        out[f"{role}x_{c}"] = out[f"{role}x_{c}"].fillna(fill)
    return out


def _attach_enc(df: pd.DataFrame, enc: dict, role: str) -> pd.DataFrame:
    """Attach element-level stats; missing elements fall back to global mean."""
    stats = enc[role]
    cols = [c for c in stats.columns if c != "n_site"]
    joined = stats[cols].reindex(df[role].to_numpy())
    out = pd.DataFrame(index=df.index)
    for c in cols:
        fill = 0.0
        if c.endswith("_mean") and c[:-5] in enc["global"]:
            fill = enc["global"][c[:-5]]
        out[f"{role}_{c}"] = joined[c].to_numpy()
        out[f"{role}_{c}"] = out[f"{role}_{c}"].fillna(fill)
    # train frequency: reliability signal for rare elements
    out[f"{role}_n_site"] = stats["n_site"].reindex(df[role].to_numpy()).fillna(0.0).to_numpy()
    return out


def build_features(df: pd.DataFrame, enc: dict, elem: pd.DataFrame) -> pd.DataFrame:
    """Build the full feature matrix."""
    F = pd.DataFrame(index=df.index)

    # (1) X-site one-hot + global stats
    for x in X_FAMILIES:
        F[f"X_is_{x}"] = (df["X"] == x).astype(float)
    F["a_eq_b"] = df["a_eq_b"].astype(float)

    # (2) A/B static periodic-table descriptors
    for role in ("A", "B"):
        sub = elem.reindex(df[role].to_numpy())
        for c in elem.columns:
            F[f"{role}_{c}"] = sub[c].to_numpy().astype(float)

    # (3) element target encodings (global + X-conditional)
    F = pd.concat(
        [
            F,
            _attach_enc(df, enc, "A"),
            _attach_enc(df, enc, "B"),
            _attach_xcond(df, enc, "A"),
            _attach_xcond(df, enc, "B"),
        ],
        axis=1,
    )

    # (4) composition-derived quantities
    F["d_en"] = F["A_en"] - F["B_en"]
    F["abs_d_en"] = F["d_en"].abs()
    F["sum_en"] = F["A_en"] + F["B_en"]
    F["d_rcov"] = F["A_r_cov"] - F["B_r_cov"]
    F["ratio_rcov"] = F["A_r_cov"] / F["B_r_cov"]
    F["d_Z"] = F["A_Z"] - F["B_Z"]
    F["d_group"] = F["A_group"] - F["B_group"]
    F["d_period"] = F["A_period"] - F["B_period"]

    # Goldschmidt tolerance factor t=(r_A+r_X)/(sqrt2 (r_B+r_X)); A radius scaled 8->12
    r_x = df["X"].map(_X_RADIUS).to_numpy() * 100.0  # pm
    r_a = F["A_r_cov"].to_numpy() * 1.30
    r_b = F["B_r_ion6"].to_numpy()
    F["tol_factor"] = (r_a + r_x) / (np.sqrt(2.0) * (r_b + r_x))
    F["oct_factor"] = r_b / r_x

    # (4b) electronic cross terms: closed-shell A + d0/d10 B -> wide gap;
    #      partially filled B d -> metallic.
    F["cfg_B_closed"] = F["B_is_cfg_d0"] + F["B_is_cfg_d10"]          # 0/1/2
    F["a_ng_b_closed"] = F["A_ng_core"] * F["cfg_B_closed"]
    F["a_ng_b_partial"] = F["A_ng_core"] * F["B_is_cfg_dpartial"]
    F["b_partial_x_alkali"] = F["B_is_cfg_dpartial"] * (F["A_is_alkali"] + F["A_is_alkaline"])
    F["metallo_both"] = F["A_is_cfg_dpartial"] * F["B_is_cfg_dpartial"]
    F["en_B_partial"] = F["B_en"] * F["B_is_cfg_dpartial"]
    F["cfg_sum"] = F["A_ox_common"] + F["B_ox_common"]
    F["cfg_absdiff"] = (F["A_ox_common"] - F["B_ox_common"]).abs()
    F["en_per_ox_A"] = F["A_en"] / F["A_ox_common"].clip(lower=1.0)
    F["en_per_ox_B"] = F["B_en"] / F["B_ox_common"].clip(lower=1.0)
    F["lp_present"] = F["A_lone_pair"] + F["B_lone_pair"]
    F["d_rad_B"] = F["B_r_ion6"] * F["B_is_cfg_dpartial"]

    # (4c) oxidation-state freedom: multivalency, d configs, neutrality
    if USE_OX:
        P = V.pair_ox_features(df, elem)
        F = pd.concat([F, P], axis=1)
        # combined multivalency x d-config criteria
        F["ox_flex_prod"] = F["A_n_ox"] * F["B_n_ox"]         # number of accessible valence combos
        F["flex_x_dpart"] = F["ox_flex_prod"] * F["both_dpart"]
        F["cb_ok_x_d0"] = F["cb_feasible"] * F["both_d0"]     # neutral-feasible and both can be d0
        F["cb_ok_x_dpart"] = F["cb_feasible"] * F["both_dpart"]
        F["d_span_over_ox"] = F["d_total_span"] / F["ox_flex_prod"].clip(lower=1.0)
        # vs frozen-valence baseline: actual accessible span
        F["ox_span_A"] = F["A_ox_span"]
        F["ox_span_B"] = F["B_ox_span"]

    # (5) train-stat cross terms: coupling of A and B character
    F["enc_gap_diff"] = F["A_gap_mean"] - F["B_gap_mean"]
    F["enc_nonmet_sum"] = F["A_nonmet_rate"] + F["B_nonmet_rate"]
    F["enc_nonmet_prod"] = F["A_nonmet_rate"] * F["B_nonmet_rate"]
    F["enc_eform_sum"] = F["A_e_form_mean"] + F["B_e_form_mean"]
    F["enc_vbm_sum"] = F["A_vbm_mean"] + F["B_vbm_mean"]
    F["enc_alat_sum"] = F["A_a_lat_mean"] + F["B_a_lat_mean"]

    return F.replace([np.inf, -np.inf], np.nan)


# ----------------------------------------------------------------------------
# 4b out-of-fold target encoding (USE_OOF_ENC switch)
# ----------------------------------------------------------------------------
_OOF_CACHE: dict = {}


def fingerprint(df: pd.DataFrame):
    """Train-table fingerprint to cache OOF features (computed once per table)."""
    return (int(df["id"].astype(np.int64).sum()), int(len(df)))


def build_features_oof(df: pd.DataFrame, elem: pd.DataFrame, n_splits: int = OOF_SPLITS):
    """OOF target-encoded features grouped by (A,B): row i sees only other groups.

    Prediction tables skip this (they use full stats), so 03/04 features are
    unchanged; only what the model sees during training differs.
    """
    from sklearn.model_selection import GroupKFold

    # Cache key includes feature switches: ablation scripts flip USE_OX /
    # USE_EXTRA_ENC on the same table, else stale cache mismatches columns.
    key = ("oof", n_splits, fingerprint(df), bool(USE_OX), bool(USE_EXTRA_ENC))
    if key in _OOF_CACHE:
        return _OOF_CACHE[key]
    groups = df["pair"].to_numpy()
    parts = []
    for trn, te in GroupKFold(n_splits=n_splits).split(df, groups=groups):
        enc_fold = fit_encoders(df.iloc[trn])
        F_te = build_features(df.iloc[te], enc_fold, elem).reset_index(drop=True)
        F_te.index = df.index[te]
        parts.append(F_te)
    out = pd.concat(parts).sort_index()
    _OOF_CACHE[key] = out
    return out


def get_xy(df: pd.DataFrame, enc: dict, elem: pd.DataFrame):
    F = build_features(df, enc, elem)
    y = df["V"].to_numpy() if "V" in df.columns else None
    return F, y


# ----------------------------------------------------------------------------
# 5 evaluation metrics
# ----------------------------------------------------------------------------
def eval_regression(y_true: np.ndarray, y_pred: np.ndarray, name: str = "") -> dict:
    from scipy.stats import spearmanr

    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    resid = y_true - y_pred
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    rho = float(spearmanr(y_true, y_pred).statistic) if len(y_true) > 2 else float("nan")
    out = {
        "model": name,
        "n": len(y_true),
        "RMSE": float(np.sqrt(ss_res / len(y_true))),
        "MAE": float(np.mean(np.abs(resid))),
        "R2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        "spearman": rho,
        "bias": float(np.mean(resid)),
    }
    for k in (20, 50, 100, 200):
        if len(y_true) > k:
            ts = set(np.argsort(y_true)[:k])
            ps = set(np.argsort(y_pred)[:k])
            out[f"top{k}"] = len(ts & ps)
    return out


def report(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    cols = [c for c in ["model", "n", "R2", "RMSE", "MAE", "bias", "spearman", "top20", "top50", "top100", "top200"] if c in df.columns]
    return df[cols]
