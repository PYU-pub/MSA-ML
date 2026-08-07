"""
shap_direction.py  —  interaction DIRECTION + CONSISTENCY heatmap.

"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==================== paths ====================
base_dir   = "results/LGB_SHAP"
signed_dir = os.path.join(base_dir, "Signed_Round_Matrices")
output_dir = os.path.join(base_dir, "interaction_direction_2")
os.makedirs(output_dir, exist_ok=True)

FEATURES_OF_INTEREST   = ["FG", 'humidity', 'anion-pKa', 'Cini', 'FG loading', 'M/V',
     'anion_charge'
]
FEATURES_DISPLAY_NAMES = ["FG",'Humidity', 'Anion pKa', 'Cini', 'FG Loading', 'M/V',  'Anion charge']

MAX_VAL   = 0.003   
ANNOT_FS  = 12
TICK_FS   = 16

# ==================== load signed per-seed matrices ====================
files = sorted(glob.glob(os.path.join(signed_dir, "*.xlsx")))
assert files, f"No signed round matrices found in {signed_dir}. Run shap_engine.py first."

mats, node_index = [], None
for f in files:
    dfm = pd.read_excel(f, index_col=0)
    node_index = list(dfm.index)
    mats.append(dfm.values)
signed = np.array(mats)
print(f"Loaded {len(files)} signed matrices, {signed.shape[1]} nodes.")

idx_of = {n: i for i, n in enumerate(node_index)}
sel = [idx_of[f] for f in FEATURES_OF_INTEREST]
m = len(sel)

# ==================== dominant direction + consistency ====================
dominant = np.zeros((m, m))
consistency = np.full((m, m), np.nan)
pair_rows = []

for a in range(m):
    for b in range(m):
        if a == b:
            continue
        vals = signed[:, sel[a], sel[b]]
        n_pos = int(np.sum(vals > 0)); n_neg = int(np.sum(vals < 0))
        consistency[a, b] = max(n_pos, n_neg) / len(vals)
        if n_pos >= n_neg:
            pos = vals[vals > 0]; dominant[a, b] = pos.mean() if len(pos) else 0
        else:
            neg = vals[vals < 0]; dominant[a, b] = neg.mean() if len(neg) else 0

for a in range(m):
    for b in range(a + 1, m):
        vals = signed[:, sel[a], sel[b]]
        n_pos = int(np.sum(vals > 0)); n_neg = int(np.sum(vals < 0))
        direction = "Synergistic" if n_pos >= n_neg else "Antagonistic"
        dom = (vals[vals > 0].mean() if n_pos else 0) if n_pos >= n_neg else (vals[vals < 0].mean() if n_neg else 0)
        pair_rows.append({
            "Feature_1": FEATURES_DISPLAY_NAMES[a], "Feature_2": FEATURES_DISPLAY_NAMES[b],
            "Direction": direction, "Dominant_Mean": dom,
            "Consistency": max(n_pos, n_neg) / len(vals),
            "Positive_Count": n_pos, "Negative_Count": n_neg,
        })

pairs_df = pd.DataFrame(pair_rows).sort_values("Dominant_Mean", key=abs, ascending=False)
pairs_df.to_excel(os.path.join(output_dir, "Feature_Pairs_Dominant_Direction.xlsx"), index=False)

tri_mask = np.triu(np.ones((m, m), dtype=bool))       # hide upper triangle + diagonal

if MAX_VAL is None:
    lower_vals = np.abs(dominant[np.tril_indices(m, k=-1)])
    max_val = float(lower_vals.max()) if lower_vals.size else 0.004
    max_val = max(max_val, 1e-6)
else:
    max_val = MAX_VAL

# ==================== combined heatmap ====================
fig, ax = plt.subplots(figsize=(10, 9))
sns.heatmap(dominant, mask=tri_mask, cmap='RdBu_r', center=0,
            vmin=-max_val, vmax=max_val, square=True,
            annot=False, linewidths=1, linecolor='white',
            xticklabels=FEATURES_DISPLAY_NAMES, yticklabels=FEATURES_DISPLAY_NAMES, ax=ax,
            cbar_kws={'label': 'Dominant Direction Mean\n(Red = Synergistic, Blue = Antagonistic)',
                      'shrink': 0.7})
for a in range(m):
    for b in range(m):
        if a <= b:
            continue
        cons = consistency[a, b]
        tc = 'white' if abs(dominant[a, b]) > max_val * 0.5 else 'black'
        ax.text(b + 0.5, a + 0.5, f"{cons*100:.0f}%", ha='center', va='center',
                fontsize=ANNOT_FS, fontweight='regular', color=tc)
ax.set_title('SHAP Interaction: Direction & Consistency\n'
             'Color = Direction & Strength   |   Annotation = Consistency (%)',
             fontsize=12, fontweight='bold', pad=16)
ax.tick_params(axis='x', rotation=90, labelsize=TICK_FS)
ax.tick_params(axis='y', rotation=0, labelsize=TICK_FS)
cbar = ax.collections[0].colorbar
cbar.ax.set_ylabel(cbar.ax.get_ylabel(), fontsize=13)
cbar.ax.tick_params(labelsize=12)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "Direction_Consistency_Combined_Heatmap.png"),
            dpi=600, bbox_inches='tight')
plt.close()
print("Saved Direction_Consistency_Combined_Heatmap.png")

# ==================== annotated heatmap (arrows + stars) ====================
fig, ax = plt.subplots(figsize=(10, 9))
annot = np.empty((m, m), dtype=object)
for a in range(m):
    for b in range(m):
        if a <= b:
            annot[a, b] = ""
            continue
        val = dominant[a, b]; cons = consistency[a, b]; cons = 0 if np.isnan(cons) else cons
        stars = "***" if cons >= 0.9 else "**" if cons >= 0.8 else "*" if cons >= 0.7 else ""
        annot[a, b] = f"{'up' if val > 0 else 'dn'}{abs(val):.3f}{stars}"
sns.heatmap(dominant, mask=tri_mask, cmap='RdBu_r', center=0,
            vmin=-max_val, vmax=max_val, square=True,
            annot=annot, fmt="", annot_kws={'size': ANNOT_FS - 2},
            linewidths=1, linecolor='white',
            xticklabels=FEATURES_DISPLAY_NAMES, yticklabels=FEATURES_DISPLAY_NAMES, ax=ax,
            cbar_kws={'label': 'Dominant Direction Mean', 'shrink': 0.7})
ax.set_title('SHAP Interaction: Dominant Direction', fontsize=12, fontweight='bold', pad=16)
ax.tick_params(axis='x', rotation=90, labelsize=TICK_FS)
ax.tick_params(axis='y', rotation=0, labelsize=TICK_FS)
cbar = ax.collections[0].colorbar
cbar.ax.set_ylabel(cbar.ax.get_ylabel(), fontsize=13)
cbar.ax.tick_params(labelsize=12)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "Dominant_Direction_Heatmap.png"), dpi=600, bbox_inches='tight')
plt.close()
print("Saved Dominant_Direction_Heatmap.png")

print("\nDone. Pairs table + 2 heatmaps in:", output_dir)
