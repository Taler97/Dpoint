# -*- coding: utf-8 -*-
"""Q2/Q3 seen-label review: seen-label-augmented answers plus surrogate tail bias quantification.

Labels are available only for seen (A,B) pairs; the rest use the surrogate V-hat.
Answer = argmin(seen V if available else V-hat).
"""
import pandas as pd, numpy as np, os, sys
sys.stdout.reconfigure(encoding='utf-8')
from scipy.stats import spearmanr

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DATA_LOCAL = os.path.join(_ROOT, "data")
DATA = os.environ.get(
    "DPOINT_DATA_DIR",
    _DATA_LOCAL,
)
OUT = os.environ.get("DPOINT_OUT_DIR", os.path.join(_ROOT, "output"))

def load(name):
    return pd.read_csv(os.path.join(DATA, name))

trv = pd.concat([load('02_castelli_train.csv'), load('03_castelli_val.csv')], ignore_index=True)
seenV = {(r.A, r.B, r.X): r.V for _, r in trv.iterrows()}
seen_pairs = set(zip(trv.A, trv.B))

print("train+val rows =", len(trv), "| seen (A,B) pairs =", len(seen_pairs))

def attach(df):
    df = df.copy()
    df['seen'] = [(r.A, r.B) in seen_pairs for _, r in df.iterrows()]
    df['seen_V'] = [seenV.get((r.A, r.B, r.X), np.nan) for _, r in df.iterrows()]
    return df

q2_full = attach(pd.read_csv(os.path.join(OUT, 'q2_pool07_scored.csv')))
q3_full = attach(pd.read_csv(os.path.join(OUT, 'q3_pool08_scored.csv')))
q2_blind = attach(pd.read_csv(os.path.join(OUT, 'q2_pool11_scored.csv')))
q3_blind = attach(pd.read_csv(os.path.join(OUT, 'q3_pool12_scored.csv')))

def seen_augmented(df):
    """Seen-label-augmented score: seen V if available, else V-hat."""
    d = df.copy()
    d['score'] = np.where(d['seen'], d['seen_V'], d['V_hat'])
    return d.sort_values('score')

# ---- answers ----
rows = []
def answer_row(q, pool_name, df, xcol='X'):
    vh = df.sort_values('V_hat').iloc[0]
    t = seen_augmented(df).iloc[0]
    rows.append(dict(question=q, pool=pool_name,
        vh_A=vh['A'], vh_B=vh['B'], vh_X=vh.get('X','-'), vh_Vhat=round(vh['V_hat'],4), vh_seen=round(vh['seen_V'],4) if pd.notna(vh['seen_V']) else np.nan,
        seen_A=t['A'], seen_B=t['B'], seen_X=t.get('X','-'), seen_score=round(t['score'],4), seen_label=round(t['seen_V'],4) if pd.notna(t['seen_V']) else np.nan, seen_Vhat=round(t['V_hat'],4),
        n_seen=int(df['seen'].sum()), n_total=len(df)))
    return vh, t

print("\n=== answers ===")
answer_row('Q2', 'full 07', q2_full)
answer_row('Q2', 'blind 11', q2_blind)
answer_row('Q3', 'full 08', q3_full)
answer_row('Q3', 'blind 12', q3_blind)
ans = pd.DataFrame(rows)
ans.to_csv(os.path.join(OUT, 'q2q3_seen_label_answers.csv'), index=False)
print(ans.to_string())

print("\n=== Q3 per-X seen-label-augmented (full pool) ===")
for X in ['O3','NO2','FO2']:
    sub = seen_augmented(q3_full[q3_full.X == X])
    top = sub.iloc[0]
    print("X=%s  ->  %s-%s  seen_V=%.4f  V_hat=%.4f  seen=%s" % (X, top.A, top.B, top.seen_V, top.V_hat, top.seen))

# ---- tail bias: top-k seen-V candidates (seen) vs their V-hat ----
print("\n=== tail bias: top-12 seen-V per X in Q3 full pool ===")
tail = []
for X in ['O3','NO2','FO2']:
    sub = q3_full[(q3_full.X == X) & q3_full.seen].copy()
    sub = sub.sort_values('seen_V')
    xsorted = q3_full[q3_full.X == X].sort_values('V_hat').reset_index(drop=True)
    rank_of = {(a, b): rk for a, b, rk in zip(xsorted.A, xsorted.B, range(1, len(xsorted) + 1))}
    for i, r in sub.head(12).iterrows():
        tail.append(dict(X=X, A=r.A, B=r.B, seen_V=r.seen_V, V_hat=r.V_hat,
                         ratio=(r.V_hat / max(r.seen_V, 1e-6)), vhat_rank=rank_of.get((r.A, r.B))))
tail = pd.DataFrame(tail)
tail.to_csv(os.path.join(OUT, 'q2q3_tail_bias.csv'), index=False)
print(tail.head(40).to_string())

# ---- overestimate factor summary (seen, low seen V) ----
seen_q3 = q3_full[q3_full.seen].copy()
low = seen_q3[seen_q3.seen_V < 1.0].copy()
print("\n=== overestimate summary (seen, seen_V<1, n=%d) ===" % len(low))
print("median V_hat/seen_V = %.1f | mean V_hat=%.3f vs mean seen_V=%.4f" % (
    np.median(low.V_hat/low.seen_V), low.V_hat.mean(), low.seen_V.mean()))
for lo, hi in [(0,0.05),(0.05,0.2),(0.2,0.5),(0.5,1.0)]:
    b = low[(low.seen_V>=lo)&(low.seen_V<hi)]
    if len(b):
        print("seen_V in [%.2f,%.2f): n=%3d  mean V_hat=%.2f  median ratio=%.1f" % (
            lo, hi, len(b), b.V_hat.mean(), np.median(b.V_hat/b.seen_V)))

# ---- mechanism: metallic fraction + shrinkage ----
print("\n=== mechanism ===")
met = (trv['gap'] == 0).mean()
print("metallic fraction in train+val = %.4f" % met)
print("mean seen V (all train+val) = %.3f" % trv['V'].mean())
# does V̂ under-predict non-metals? check: for seen non-metallic low-V, what is V̂?
nm = trv[trv['gap'] > 0]
print("non-metallic rows in train+val = %d, mean V = %.3f" % (len(nm), nm['V'].mean()))

# ---- spearman per X among seen ----
print("\n=== Spearman(V_hat, seen_V) among seen, per X ===")
for X, sub in seen_q3.groupby('X'):
    s = sub.dropna(subset=['seen_V'])
    rho,_ = spearmanr(s.V_hat, s.seen_V)
    print("X=%s  n=%d  rho=%.4f" % (X, len(s), rho))
