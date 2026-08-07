"""
shap_engine.py  —  compute SHAP + SHAP interaction on the FINAL LightGBM model

Outputs (into OUTPUT_DIR):
  - SHAP_beeswarm_all_seeds.png                 (original features, 3 FG shown SEPARATELY)
  - Averaged_SHAP_importance_separate.xlsx      (3 FG separate; for the importance/beeswarm display)
  - Averaged_SHAP_importance.xlsx               (FG loading grouped; drives network node size)
  - Averaged_SHAP_interaction_matrix.xlsx       (grouped, |interaction|, mean over seeds; for network)
  - Individual_Round_Matrices/round_<seed>.xlsx (grouped, |interaction| per seed; for 95th-pct network)
  - Signed_Round_Matrices/round_<seed>.xlsx     (grouped, SIGNED per seed; for direction heatmap)
"""

import os
import numpy as np
import pandas as pd
import shap
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common as C   # reuse DATA_PATH, feature cols, preprocessor

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
OUTPUT_DIR = "results/LGB_SHAP"
RESULTS_FILE = "results/LGB/lgb_results_all_seeds.xlsx"

SEEDS = C.RANDOM_SEEDS


def _parse_params(raw):
    """Turn the stored best_params cell into a clean dict without the 'lgb__' prefix."""
    import ast
    if isinstance(raw, str):
        d = ast.literal_eval(raw)
    else:
        d = dict(raw)
    out = {}
    for k, v in d.items():
        key = k.split("__", 1)[1] if "__" in k else k
        out[key] = v
    # ensure integer-typed params are ints
    for ik in ("n_estimators", "max_depth", "min_child_samples", "num_leaves"):
        if ik in out and out[ik] is not None:
            out[ik] = int(out[ik])
    return out


def load_best_params_per_seed():
    """
    Returns {seed: params_dict}. Reads the run_lgb results file, which has one row
    per seed with a 'best_params' column and a 'seed' column (plus 'mean'/'std' rows).
    """
    df = pd.read_excel(RESULTS_FILE)
    # keep only real per-seed rows: best_params present and looks like a dict
    df = df[df["best_params"].notna()].copy()
    df = df[df["best_params"].astype(str).str.strip().str.startswith("{")]
    df["seed"] = df["seed"].astype(float).astype(int)
    mapping = {}
    for _, row in df.iterrows():
        mapping[int(row["seed"])] = _parse_params(row["best_params"])
    return mapping

# the three collinear functional-group features to group at interpretation level
FG_GROUP = ["N%", "FG:RU", "IE-capacity"]
FG_NAME  = "FG loading"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Individual_Round_Matrices"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "Signed_Round_Matrices"), exist_ok=True)


# ----------------------------------------------------------------------
# helpers: build column -> node mappings
# ----------------------------------------------------------------------
def build_parent_map(transformed_names, group_fg=True):
    """
    Map each transformed (one-hot/scaled) column to a display 'node'.
      - num__X                 -> X            (or 'FG loading' if X in FG_GROUP and group_fg)
      - cat__<feat>_<cat>      -> <feat>       (parent categorical: pore/matrix/FG)
    Returns (parents list aligned to transformed_names, ordered unique node list).
    """
    parents = []
    for name in transformed_names:
        if name.startswith("num__"):
            base = name[len("num__"):]
            if group_fg and base in FG_GROUP:
                parents.append(FG_NAME)
            else:
                parents.append(base)
        elif name.startswith("cat__"):
            rest = name[len("cat__"):]
            parent = None
            for c in C.CATEGORICAL_COLS:               # pore / matrix / FG
                if rest == c or rest.startswith(c + "_"):
                    parent = c
                    break
            parents.append(parent if parent else rest)
        else:
            parents.append(name)
    # ordered unique
    nodes, seen = [], set()
    for p in parents:
        if p not in seen:
            nodes.append(p); seen.add(p)
    return parents, nodes


def group_indicator(parents, nodes):
    """T x K indicator matrix: M[t,k]=1 if transformed col t belongs to node k."""
    M = np.zeros((len(parents), len(nodes)))
    idx = {n: k for k, n in enumerate(nodes)}
    for t, p in enumerate(parents):
        M[t, idx[p]] = 1.0
    return M


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------
def main():
    df = C.load_data()
    df = df.dropna(subset=C.FEATURE_COLS + [C.TARGET_COL]).reset_index(drop=True)
    X, y = df[C.FEATURE_COLS], df[C.TARGET_COL]

    best_per_seed = load_best_params_per_seed()
    missing = [s for s in SEEDS if s not in best_per_seed]
    if missing:
        raise ValueError(f"No best_params found for seeds {missing} in {RESULTS_FILE}")

    # grouped nodes (FG loading grouped) and separate nodes (3 FG separate)
    parents_g = nodes_g = M_g = None
    parents_s = nodes_s = M_s = None

    beeswarm_shap, beeswarm_val = [], []      # separate-FG, original-feature level, for beeswarm
    imp_sep_acc = []                          # separate importance per seed
    imp_grp_acc = []                          # grouped importance per seed
    inter_abs_acc = []                        # grouped |interaction| per seed (for network avg)
    dep_acc = []

    for seed in SEEDS:
        params = best_per_seed[seed]                       # this seed's own tuned params
        est = lgb.LGBMRegressor(objective="regression", verbose=-1,
                                random_state=seed, **params)
        pipe = C.make_pipeline(est, "lgb")
        pipe.fit(X, y)

        pre = pipe.named_steps["pre"]
        model = pipe.named_steps["lgb"]
        pre_X = pre.transform(X)
        tnames = list(pre.get_feature_names_out(C.FEATURE_COLS))

        if nodes_g is None:
            parents_g, nodes_g = build_parent_map(tnames, group_fg=True)
            parents_s, nodes_s = build_parent_map(tnames, group_fg=False)
            M_g = group_indicator(parents_g, nodes_g)
            M_s = group_indicator(parents_s, nodes_s)

        expl = shap.TreeExplainer(model)
        sv = expl.shap_values(pre_X)                       # (n, T)
        iv = expl.shap_interaction_values(pre_X)           # (n, T, T)

        # ---- aggregate SHAP values to nodes ----
        sv_sep = sv @ M_s                                  # (n, K_sep)  3 FG separate
        sv_grp = sv @ M_g                                  # (n, K_grp)  FG loading grouped

        # ---- aggregate interaction to grouped nodes ----
        # GI[n,a,b] = sum_{i in a, j in b} iv[n,i,j] = M_g^T iv M_g  per sample
        iv_grp = np.einsum("nij,ik,jl->nkl", iv, M_g, M_g) # (n, K_grp, K_grp)

        # ---- accumulate ----
        beeswarm_shap.append(sv_sep)
        # feature values for coloring: numeric -> real value; categorical -> ordinal code
        val_mat = np.zeros((len(X), len(nodes_s)))
        for k, node in enumerate(nodes_s):
            if node in C.CATEGORICAL_COLS:
                val_mat[:, k] = pd.factorize(X[node].astype(str))[0]
            else:
                val_mat[:, k] = X[node].values
        beeswarm_val.append(val_mat)

        imp_sep_acc.append(np.abs(sv_sep).mean(0))
        imp_grp_acc.append(np.abs(sv_grp).mean(0))

        # ---- per-point export for dependence plots (all features, this seed) ----
        dep_seed = {"seed": seed}
        for k, node in enumerate(nodes_s):
            dep_seed[f"val__{node}"]  = X[node].values          # real value (string if categorical)
            dep_seed[f"shap__{node}"] = sv_sep[:, k]            # aggregated SHAP for this feature
        dep_acc.append(pd.DataFrame(dep_seed))

        gi_mean_abs = np.abs(iv_grp).mean(0)               # (K,K) |interaction| this seed
        gi_mean_signed = iv_grp.mean(0)                    # (K,K) signed this seed
        inter_abs_acc.append(gi_mean_abs)

        pd.DataFrame(gi_mean_abs, index=nodes_g, columns=nodes_g).to_excel(
            os.path.join(OUTPUT_DIR, "Individual_Round_Matrices", f"round_{seed}.xlsx"))
        pd.DataFrame(gi_mean_signed, index=nodes_g, columns=nodes_g).to_excel(
            os.path.join(OUTPUT_DIR, "Signed_Round_Matrices", f"round_{seed}.xlsx"))
        print(f"  seed {seed} done")

    # ---- per-point value + SHAP for ALL features (for any dependence plot later) ----
    pd.concat(dep_acc, ignore_index=True).to_excel(
        os.path.join(OUTPUT_DIR, "all_features_values_and_shap.xlsx"), index=False)

    # ---- importance tables ----
    # ---- importance tables (mean + std over seeds = error bars) ----
    imp_sep_arr = np.array(imp_sep_acc)  # (n_seeds, K_sep)
    imp_sep = pd.DataFrame({
        "Feature": nodes_s,
        "Mean_Abs_SHAP": imp_sep_arr.mean(0),
        "Std_Abs_SHAP": imp_sep_arr.std(0),  # <- error bar
        "SEM_Abs_SHAP": imp_sep_arr.std(0) / np.sqrt(imp_sep_arr.shape[0]),
    }).sort_values("Mean_Abs_SHAP", ascending=False)
    imp_sep.to_excel(os.path.join(OUTPUT_DIR, "Averaged_SHAP_importance_separate.xlsx"), index=False)
    # every seed
    pd.DataFrame(imp_sep_arr, columns=nodes_s, index=[f"seed_{s}" for s in SEEDS]) \
        .to_excel(os.path.join(OUTPUT_DIR, "PerSeed_SHAP_importance_separate.xlsx"))

    imp_grp_arr = np.array(imp_grp_acc)  # (n_seeds, K_grp)
    imp_grp = pd.DataFrame({
        "Feature": nodes_g,
        "Mean_Abs_SHAP": imp_grp_arr.mean(0),
        "Std_Abs_SHAP": imp_grp_arr.std(0),  # <- error bar
        "SEM_Abs_SHAP": imp_grp_arr.std(0) / np.sqrt(imp_grp_arr.shape[0]),
    }).sort_values("Mean_Abs_SHAP", ascending=False)
    imp_grp.to_excel(os.path.join(OUTPUT_DIR, "Averaged_SHAP_importance.xlsx"), index=False)
    pd.DataFrame(imp_grp_arr, columns=nodes_g, index=[f"seed_{s}" for s in SEEDS]) \
        .to_excel(os.path.join(OUTPUT_DIR, "PerSeed_SHAP_importance.xlsx"))

    # ---- averaged grouped |interaction| matrix (for network) ----
    avg_inter = np.mean(inter_abs_acc, 0)
    pd.DataFrame(avg_inter, index=nodes_g, columns=nodes_g).to_excel(
        os.path.join(OUTPUT_DIR, "Averaged_SHAP_interaction_matrix.xlsx"))

    # ---- beeswarm (all seeds combined, original features, 3 FG separate) ----
    all_shap = np.vstack(beeswarm_shap)
    all_val  = np.vstack(beeswarm_val)
    shap.summary_plot(all_shap, all_val, feature_names=nodes_s, show=False)
    plt.title("SHAP Summary — LightGBM (all seeds combined)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "SHAP_beeswarm_all_seeds.png"), dpi=300, bbox_inches="tight")
    plt.close()

    print("\nNodes (grouped):", nodes_g)
    print("Saved everything to", OUTPUT_DIR)


if __name__ == "__main__":
    main()
