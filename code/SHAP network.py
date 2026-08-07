"""
shap_network.py  —  circular SHAP interaction network.

"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colorbar import ColorbarBase
from matplotlib.colors import Normalize, PowerNorm
import networkx as nx
from tqdm import tqdm

# ==================== 1. paths (point at shap_engine.py outputs) ====================
base_dir        = "results/LGB_SHAP"
input_file_avg  = os.path.join(base_dir, "Averaged_SHAP_interaction_matrix.xlsx")
importance_file = os.path.join(base_dir, "Averaged_SHAP_importance.xlsx")   # grouped (has 'FG loading')
rounds_dir      = os.path.join(base_dir, "Individual_Round_Matrices")
output_dir      = base_dir

# ==================== 2. visualization config ====================
# node names must match the engine's grouped node names (common.py column names)
CUSTOM_FEATURE_ORDER = [
    'matrix', 'humidity', 'Vp', 'M/V', 'anion_charge', 'pore',
    'FG', 'BET',
    'Cini', 'water_retention', 'anion-pKa', 'T',
    'FG loading'
]

FEATURE_NAME_MAPPING = {
    'matrix':          'Matrix Type',
    'FG':              'Functional Group',
    'FG loading':      'FG Loading',
    'pore':            'Pore type',
    'BET':             'BET',
    'Vp':              'Vp',
    'anion_charge':    'Anion Charge',
    'anion-pKa':       'Anion pKa',
    'water_retention': 'Water Retention',
    'T':               'T',
    'Cini':            'Cini',
    'humidity':        'Humidity',
    'M/V':             'M/V',
}

FONT_CONFIG = {'title': 20, 'node_label': 20, 'cbar_title': 18, 'cbar_tick': 16}
BASE_THRESHOLD = 0.002
TOP_N_EDGES = 20
NODE_BORDER_WIDTH = 0
LABEL_HORIZONTAL_NUDGE = -0.05

# ---- edge visual tuning (does NOT change the underlying data / ranking) ----

EDGE_GAMMA     = 1
WIDTH_MIN      = 3.0
WIDTH_SPAN     = 6.0
ALPHA_MIN      = 0.5
ALPHA_SPAN     = 0.45
COLOR_PCTL_CAP = 100


# ==================== 3. drawing function (unchanged styling) ====================
def draw_circular_network(interaction_matrix, feature_importance, title, output_filename):
    print(f"\n--- Processing: {title} ---")
    edges = []
    n = len(interaction_matrix)
    all_values = interaction_matrix.values[np.triu_indices(n, k=1)]
    current_threshold = BASE_THRESHOLD
    if np.sum(all_values > current_threshold) < 5:
        print(f"  Warning: threshold {BASE_THRESHOLD} too high, using median.")
        current_threshold = np.percentile(all_values, 50)

    for i in range(n):
        for j in range(i + 1, n):
            val = interaction_matrix.iloc[i, j]
            if val > current_threshold:
                edges.append({'Feature1': interaction_matrix.index[i],
                              'Feature2': interaction_matrix.columns[j], 'Interaction': val})

    edges_df = pd.DataFrame(edges).sort_values('Interaction', ascending=False)
    if TOP_N_EDGES and len(edges_df) > TOP_N_EDGES:
        edges_df = edges_df.head(TOP_N_EDGES)

    G = nx.Graph()
    G.add_nodes_from(interaction_matrix.index.tolist())
    if not edges_df.empty:
        for _, row in edges_df.iterrows():
            G.add_edge(row['Feature1'], row['Feature2'], weight=row['Interaction'])

    if feature_importance:
        node_imp_vals = {node: feature_importance.get(node, 0) for node in G.nodes()}
    else:
        dc = nx.degree_centrality(G); md = max(dc.values()) if dc else 1
        node_imp_vals = {n: d / md for n, d in dc.items()}

    imp_list = list(node_imp_vals.values())
    if imp_list and max(imp_list) > min(imp_list):
        min_imp, max_imp = min(imp_list), max(imp_list)
        node_norm = {n: (v - min_imp) / (max_imp - min_imp) for n, v in node_imp_vals.items()}
    else:
        node_norm = {n: 0.5 for n in G.nodes()}; min_imp, max_imp = 0, 1

    if G.number_of_edges() > 0:
        ew = [G[u][v]['weight'] for u, v in G.edges()]
        min_w = min(ew)
        max_w = np.percentile(ew, COLOR_PCTL_CAP) if COLOR_PCTL_CAP < 100 else max(ew)
        rng = max_w - min_w if max_w > min_w else 1
        # gamma position (0..1) used for LINE WIDTH
        edge_lin  = [min(max((w - min_w) / rng, 0.0), 1.0) for w in ew]
        edge_wpos = [e ** EDGE_GAMMA for e in edge_lin]
        # PowerNorm used for COLOR so the colorbar (true-value ticks) stays consistent
        edge_cnorm = PowerNorm(gamma=EDGE_GAMMA, vmin=min_w, vmax=max(ew))
    else:
        edge_wpos = []; edge_cnorm = None; min_w, max_w = 0, 0

    fig, ax = plt.subplots(figsize=(14, 12), facecolor='white')

    ordered = [f for f in CUSTOM_FEATURE_ORDER if f in G.nodes()]
    ordered += [nd for nd in G.nodes() if nd not in ordered]
    pos = {}
    N = len(ordered)
    for i, node in enumerate(ordered):
        theta = (np.pi / 2) - (2.0 * np.pi * i / N)
        pos[node] = np.array([np.cos(theta), np.sin(theta)])

    edge_cmap = mcolors.LinearSegmentedColormap.from_list('p', ['#E6E6FA', '#9370DB', '#4B0082'])
    node_cmap = mcolors.LinearSegmentedColormap.from_list('g', ['#90EE90', '#3CB371', '#006400'])

    if edge_wpos:
        for (u, v), wpos, wraw in zip(G.edges(), edge_wpos, [G[u][v]['weight'] for u, v in G.edges()]):
            ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                    color=edge_cmap(edge_cnorm(wraw)),
                    linewidth=WIDTH_MIN + wpos * WIDTH_SPAN,
                    alpha=ALPHA_MIN + wpos * ALPHA_SPAN, zorder=1)

    for node in G.nodes():
        x, y = pos[node]
        ax.scatter(x, y, s=1000 + node_norm[node] * 1500, c=[node_cmap(node_norm[node])],
                   edgecolors='black', linewidths=NODE_BORDER_WIDTH, zorder=2, alpha=0.95)

    for node in G.nodes():
        x, y = pos[node]
        lx, ly = x * 1.14, y * 1.14
        if x > 0.1:   lx += LABEL_HORIZONTAL_NUDGE
        elif x < -0.1: lx -= LABEL_HORIZONTAL_NUDGE
        ha = 'left' if x > 0.1 else 'right' if x < -0.1 else 'center'
        va = 'bottom' if y > 0.1 else 'top' if y < -0.1 else 'center'
        ax.text(lx, ly, FEATURE_NAME_MAPPING.get(node, node),
                fontsize=FONT_CONFIG['node_label'], fontweight='bold', ha=ha, va=va, zorder=3)

    ax.set_title(title, fontsize=FONT_CONFIG['title'], fontweight='bold', pad=30)
    ax.set_xlim(-1.4, 1.4); ax.set_ylim(-1.4, 1.4); ax.axis('off'); ax.set_aspect('equal')

    if G.number_of_edges() > 0:
        cax1 = fig.add_axes([0.82, 0.65, 0.02, 0.25])
        cb1 = ColorbarBase(cax1, cmap=edge_cmap, norm=edge_cnorm)
        cb1.set_label('Interaction Strength', fontsize=FONT_CONFIG['cbar_title'], fontweight='bold')
        cb1.ax.tick_params(labelsize=FONT_CONFIG['cbar_tick'])
    cax2 = fig.add_axes([0.82, 0.05, 0.02, 0.25])
    cb2 = ColorbarBase(cax2, cmap=node_cmap, norm=Normalize(vmin=min_imp, vmax=max_imp))
    cb2.set_label('Feature Importance', fontsize=FONT_CONFIG['cbar_title'], fontweight='bold')
    cb2.ax.tick_params(labelsize=FONT_CONFIG['cbar_tick'])

    plt.tight_layout(rect=[0, 0, 0.9, 1])
    plt.savefig(os.path.join(output_dir, output_filename), dpi=600, bbox_inches='tight', facecolor='white')
    print(f"  Saved: {output_filename}")
    plt.close()


# ==================== 5. SI full interaction heatmap ====================
def draw_full_interaction_heatmap(interaction_matrix, output_filename,
                                  display_names=None, lower_triangle=True, annotate=True):
    """
    Full 13x13 grouped interaction matrix as a heatmap for the Supporting Information.
    Same data source as the network figure (Averaged_SHAP_interaction_matrix.xlsx),
    so the SI provides the complete matrix behind the top-N network edges.
    """
    import seaborn as sns
    M = interaction_matrix.copy()
    names = [(display_names or {}).get(n, n) for n in M.index]
    A = M.values.astype(float).copy()

    #
    mask = np.zeros_like(A, dtype=bool)
    np.fill_diagonal(mask, True)
    if lower_triangle:
        mask[np.triu_indices_from(mask, k=1)] = True

    #
    annot_labels = np.empty_like(A, dtype=object)
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            annot_labels[i, j] = "" if mask[i, j] else f"{A[i, j]:.3f}"

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(A, mask=mask, cmap="Purples", square=True,
                xticklabels=names, yticklabels=names,
                annot=annot_labels, fmt="", annot_kws={"size": 9},
                linewidths=0.5, linecolor="white",
                cbar_kws={"label": "Mean |SHAP interaction|", "shrink": 0.8}, ax=ax)
    ax.set_title("SHAP Feature Interaction Matrix (full, grouped)",
                 fontsize=14, fontweight="bold", pad=16)
    ax.tick_params(axis="x", rotation=90, labelsize=11)
    ax.tick_params(axis="y", rotation=0, labelsize=11)
    cbar = ax.collections[0].colorbar
    cbar.ax.set_ylabel(cbar.ax.get_ylabel(), fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, output_filename), dpi=600, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output_filename}")


# ==================== 6. main ====================
if __name__ == "__main__":
    try:
        idf = pd.read_excel(importance_file)
        feature_importance = dict(zip(idf['Feature'], idf['Mean_Abs_SHAP']))
    except Exception as e:
        print(f"Importance load failed ({e}); using degree centrality.")
        feature_importance = {}

    if os.path.exists(input_file_avg):
        avg = pd.read_excel(input_file_avg, index_col=0)
        draw_circular_network(avg, feature_importance,
                              "SHAP Feature Interaction Network (Average)",
                              "Network_Average_Custom_2.png")
        # SI: full interaction matrix as a heatmap (same data, complete)
        draw_full_interaction_heatmap(avg, "SI_Full_Interaction_Heatmap.png",
                                      display_names=FEATURE_NAME_MAPPING,
                                      lower_triangle=True, annotate=True)

    round_files = glob.glob(os.path.join(rounds_dir, "*.xlsx"))
    if round_files:
        mats = [pd.read_excel(f, index_col=0).values for f in tqdm(round_files, desc="rounds")]
        p95 = np.percentile(np.array(mats), 95, axis=0)
        ref = pd.read_excel(round_files[0], index_col=0)
        draw_circular_network(pd.DataFrame(p95, index=ref.index, columns=ref.columns),
                              feature_importance,
                              "SHAP Feature Interaction Network (95th Percentile)",
                              "Network_95th_Percentile_Custom_2.png")
    print("\nDone.")
