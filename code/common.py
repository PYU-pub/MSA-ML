"""
common.py  —  shared skeleton for all five models (RF / XGB / LGB / CatBoost / MLP)

Every model script imports from here so that data loading, splitting, preprocessing,
cross-validation, and evaluation are IDENTICAL across models (guarantees comparability
and closes the inner-CV leakage flagged by reviewers).

Each model script only supplies:  (1) an estimator name/key,  (2) its param_dist.
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, learning_curve
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyRegressor
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# models that support exact TreeExplainer; everything else falls back to KernelExplainer
TREE_MODELS = ("rf", "xgb", "lgb", "cat")

# =====================================================================
# 1. GLOBAL CONFIG  —  defined ONCE, shared by every model
# =====================================================================
DATA_PATH  = "data/MSA data.xlsx"

CATEGORICAL_COLS = ["pore", "matrix", "FG"]
NUMERIC_COLS = [
    "water_retention", "BET", "Vp", "N%", "FG:RU", "IE-capacity",
    "anion_charge", "anion-pKa", "T", "humidity", "Cini", "M/V",
]
TARGET_COL   = "Qe"
GROUP_COL    = "expID"      # one unique experimental condition
SOURCE_COL   = "source"     # 'exp' vs 'collect'
RESIN_COL    = "resin"      # <-- set to the actual resin-ID column name for leave-one-resin-out
RANDOM_SEEDS = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
TEST_FRAC    = 0.2
N_ITER       = 100
CV_SPLITS    = 5

FEATURE_COLS = CATEGORICAL_COLS + NUMERIC_COLS


# =====================================================================
# 2. DATA + SPLITTING  (grouped by expID, per source, as in your originals)
# =====================================================================
def load_data():
    df = pd.read_excel(DATA_PATH)
    for c in CATEGORICAL_COLS:
        df[c] = df[c].astype(str)
    return df


def group_sample(df, group_col, frac, seed):
    groups = df[group_col].unique()
    n_test = int(np.round(len(groups) * frac))
    rng = np.random.RandomState(seed)
    test_groups = rng.choice(groups, n_test, replace=False)
    test_df  = df[df[group_col].isin(test_groups)].copy()
    train_df = df[~df[group_col].isin(test_groups)].copy()
    return train_df, test_df


def make_split(df, seed):
    """Outer train/test split, grouped by expID, done separately per source."""
    df_exp     = df[df[SOURCE_COL] == "exp"].copy()
    df_collect = df[df[SOURCE_COL] == "collect"].copy()
    exp_tr, exp_te         = group_sample(df_exp, GROUP_COL, TEST_FRAC, seed)
    col_tr, col_te         = group_sample(df_collect, GROUP_COL, TEST_FRAC, seed)
    train_df = pd.concat([exp_tr, col_tr]).reset_index(drop=True)
    test_df  = pd.concat([exp_te, col_te]).reset_index(drop=True)
    return train_df, test_df


# =====================================================================
# 3. PREPROCESSING  —  inside the Pipeline, so it is refit within each CV fold
# =====================================================================
def make_preprocessor():
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
        ("num", StandardScaler(), NUMERIC_COLS),
    ])


def make_pipeline(estimator, model_key):
    return Pipeline([("pre", make_preprocessor()), (model_key, estimator)])


# =====================================================================
# 4. METRICS
# =====================================================================
def _metrics(y_true, y_pred):
    return dict(
        r2  = r2_score(y_true, y_pred),
        rmse= mean_squared_error(y_true, y_pred) ** 0.5,
        mae = mean_absolute_error(y_true, y_pred),
    )


# =====================================================================
# 5. MAIN EXPERIMENT  —  identical protocol for every model
# =====================================================================
def run_model(estimator, param_dist, model_key, output_dir):
    """
    estimator  : an unfitted sklearn-compatible regressor
    param_dist : dict of hyperparameter search space (keys prefixed with model_key + '__')
    model_key  : short name used as the pipeline step name, e.g. 'rf', 'xgb'
    """
    os.makedirs(output_dir, exist_ok=True)
    df = load_data()
    results, all_test_preds = [], []

    for seed in RANDOM_SEEDS:
        train_df, test_df = make_split(df, seed)
        X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL]
        X_test,  y_test  = test_df[FEATURE_COLS],  test_df[TARGET_COL]
        groups_train = train_df[GROUP_COL]                      # <-- grouping key for inner CV

        pipe = make_pipeline(estimator, model_key)
        pipe.set_params(**{f"{model_key}__random_state": seed} if _has_random_state(estimator) else {})

        cv = GroupKFold(n_splits=CV_SPLITS)                     # <-- GROUPED inner CV
        rs = RandomizedSearchCV(
            pipe, param_dist, n_iter=N_ITER, scoring="r2",
            n_jobs=-1, cv=cv, random_state=seed, return_train_score=True,
        )
        rs.fit(X_train, y_train, groups=groups_train)          # <-- pass groups
        best = rs.best_estimator_

        row = {"seed": seed, "best_params": rs.best_params_,
               "cv_r2_mean": rs.cv_results_["mean_test_score"][rs.best_index_],
               "cv_r2_std":  rs.cv_results_["std_test_score"][rs.best_index_]}
        for split, X, y in [("train", X_train, y_train), ("test", X_test, y_test)]:
            m = _metrics(y, best.predict(X))
            row.update({f"{split}_{k}": v for k, v in m.items()})
        results.append(row)

        tp = test_df.copy()
        tp["Qe_pred"] = best.predict(X_test)
        tp["random_state"] = seed
        all_test_preds.append(tp[[GROUP_COL, TARGET_COL, "Qe_pred", "random_state"]])

    results_df = pd.DataFrame(results)
    num = results_df.select_dtypes("number")
    results_df.loc["mean"] = num.mean()
    results_df.loc["std"]  = num.std()
    results_df.to_excel(os.path.join(output_dir, f"{model_key}_results_all_seeds.xlsx"))
    pd.concat(all_test_preds).to_excel(
        os.path.join(output_dir, f"{model_key}_test_predict_vs_actual.xlsx"), index=False)

    print(f"[{model_key}] test R2 = {results_df.loc['mean','test_r2']:.3f} "
          f"+/- {results_df.loc['std','test_r2']:.3f} | "
          f"train R2 = {results_df.loc['mean','train_r2']:.3f}")
    return results_df


def _has_random_state(estimator):
    return "random_state" in estimator.get_params()


# =====================================================================
# 6. NAIVE BASELINES
# =====================================================================
def run_naive_baselines(group_keys=("anion-pKa", "FG")):
    """
    Reports two references on the SAME 10-seed grouped test splits:
      - global mean  (DummyRegressor)
      - group-mean   (predict the training mean of the row's group)
    group_keys: columns used to define strata for the group-mean baseline.
    """
    df = load_data()
    out = []
    for seed in RANDOM_SEEDS:
        train_df, test_df = make_split(df, seed)
        y_train, y_test = train_df[TARGET_COL], test_df[TARGET_COL]

        # global mean
        dummy = DummyRegressor(strategy="mean").fit(train_df[FEATURE_COLS], y_train)
        gm = _metrics(y_test, dummy.predict(test_df[FEATURE_COLS]))
        out.append({"seed": seed, "baseline": "global_mean", **gm})

        # group mean
        for key in group_keys:
            lut = train_df.groupby(key)[TARGET_COL].mean()
            fallback = y_train.mean()
            pred = test_df[key].map(lut).fillna(fallback).values
            gmet = _metrics(y_test, pred)
            out.append({"seed": seed, "baseline": f"group_mean[{key}]", **gmet})

    bdf = pd.DataFrame(out)
    summary = bdf.groupby("baseline")[["r2", "rmse", "mae"]].agg(["mean", "std"])
    print("\n=== Naive baselines (mean over seeds) ===")
    print(summary.round(3))
    return bdf, summary


# =====================================================================
# 7. LEARNING CURVE
# =====================================================================
def compute_learning_curve(estimator, param_dist_fixed, model_key,
                           output_dir=None, seeds=None, n_points=6):
    """
    Grouped learning curve AVERAGED over multiple seeds, so its scale matches the
    10-seed test-R2 protocol used elsewhere. Saves a diagnostic plot.

    param_dist_fixed : chosen hyperparameters WITHOUT the model_key prefix.
    seeds            : list of seeds to average over (defaults to all RANDOM_SEEDS).
    Interpretation:
      - CV still rising at full size  -> data-limited (more data would help)
      - CV plateaued, gap large       -> overfitting
    """
    seeds = seeds if seeds is not None else RANDOM_SEEDS
    df = load_data()
    fracs = np.linspace(0.2, 1.0, n_points)

    tr_curves, cv_curves, size_ref = [], [], None
    for seed in seeds:
        train_df, _ = make_split(df, seed)
        X, y = train_df[FEATURE_COLS], train_df[TARGET_COL]
        groups = train_df[GROUP_COL]

        est = estimator
        if _has_random_state(est):
            est = est.set_params(random_state=seed)
        if param_dist_fixed:
            est = est.set_params(**param_dist_fixed)
        pipe = make_pipeline(est, model_key)
        cv = GroupKFold(n_splits=CV_SPLITS)

        sizes, tr, cvs = learning_curve(
            pipe, X, y, groups=groups, cv=cv, scoring="r2", n_jobs=-1,
            train_sizes=fracs,
        )
        # align by fraction index (absolute sizes differ slightly per seed)
        tr_curves.append(tr.mean(1))
        cv_curves.append(cvs.mean(1))
        size_ref = sizes if size_ref is None else size_ref

    tr_curves = np.vstack(tr_curves)
    cv_curves = np.vstack(cv_curves)
    tr_m, tr_s = tr_curves.mean(0), tr_curves.std(0)
    cv_m, cv_s = cv_curves.mean(0), cv_curves.std(0)

    print(f"\n=== Learning curve ({model_key}) — averaged over {len(seeds)} seeds ===")
    for f, a, b in zip(fracs, tr_m, cv_m):
        print(f"  frac={f:.1f}   train={a:.3f}   cv={b:.3f}   gap={a-b:.3f}")
    final_gap = tr_m[-1] - cv_m[-1]
    trend = cv_m[-1] - cv_m[max(0, len(cv_m) - 3)]
    print(f"  final gap = {final_gap:.3f}; CV change over last points = {trend:+.3f} "
          f"({'data-limited' if trend > 0.02 else 'plateaued'})")

    plt.figure(figsize=(6, 4.5), dpi=200)
    plt.plot(size_ref, tr_m, "o-", color="#C00000", label="Training R²")
    plt.fill_between(size_ref, tr_m - tr_s, tr_m + tr_s, color="#C00000", alpha=0.15)
    plt.plot(size_ref, cv_m, "s-", color="#1F3864", label="Cross-validation R²")
    plt.fill_between(size_ref, cv_m - cv_s, cv_m + cv_s, color="#1F3864", alpha=0.15)
    plt.xlabel("Training set size")
    plt.ylabel("R²")
    plt.title(f"Learning curve — {model_key}  (final gap = {final_gap:.2f}, {len(seeds)} seeds)")
    plt.legend(loc="best", frameon=False)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    out = output_dir or "."
    os.makedirs(out, exist_ok=True)
    fpath = os.path.join(out, f"{model_key}_learning_curve.png")
    plt.savefig(fpath)
    plt.close()
    print(f"  saved plot -> {fpath}")
    return size_ref, tr_m, cv_m


# =====================================================================
# 8. LEAVE-ONE-RESIN-OUT CV
# =====================================================================
def run_leave_one_resin_out(estimator, param_dist, model_key, output_dir,
                            seed=RANDOM_SEEDS[0]):
    """
    Each resin is held out once. Hyperparameters tuned on the remaining resins
    with grouped (expID) inner CV, then predict the held-out resin.
    Requires RESIN_COL to be set to the real resin-identifier column.
    """
    os.makedirs(output_dir, exist_ok=True)
    df = load_data()
    if RESIN_COL not in df.columns:
        raise KeyError(f"Set RESIN_COL to your resin-ID column; '{RESIN_COL}' not found.")

    rows = []
    for resin in df[RESIN_COL].unique():
        train_df = df[df[RESIN_COL] != resin]
        test_df  = df[df[RESIN_COL] == resin]
        if len(test_df) == 0 or len(train_df) == 0:
            continue
        X_tr, y_tr = train_df[FEATURE_COLS], train_df[TARGET_COL]
        X_te, y_te = test_df[FEATURE_COLS],  test_df[TARGET_COL]

        pipe = make_pipeline(estimator, model_key)
        cv = GroupKFold(n_splits=min(CV_SPLITS, train_df[GROUP_COL].nunique()))
        rs = RandomizedSearchCV(pipe, param_dist, n_iter=N_ITER, scoring="r2",
                                n_jobs=-1, cv=cv, random_state=seed)
        rs.fit(X_tr, y_tr, groups=train_df[GROUP_COL])
        m = _metrics(y_te, rs.best_estimator_.predict(X_te))
        m.update({"resin": resin, "n_test": len(test_df)})
        rows.append(m)

    loro = pd.DataFrame(rows)
    loro.to_excel(os.path.join(output_dir, f"{model_key}_leave_one_resin_out.xlsx"), index=False)
    print(f"\n=== Leave-one-resin-out ({model_key}) ===")
    print(f"  mean per-resin R2 = {loro['r2'].mean():.3f}  (compare against naive baselines)")
    return loro


# =====================================================================
# 9. SHAP  —  call ONLY from the best model's script (not all five)
# =====================================================================
def _make_explainer_and_values(model_key, fitted_model, pre_X):
    if model_key in TREE_MODELS:
        explainer = shap.TreeExplainer(fitted_model)
        vals = explainer(pre_X, check_additivity=False).values
    else:
        background = pre_X[:50] if pre_X.shape[0] > 50 else pre_X
        explainer = shap.KernelExplainer(fitted_model.predict, background)
        vals = explainer.shap_values(pre_X, nsamples=100)
    return vals


def run_shap(estimator, best_params_no_prefix, model_key, output_dir):
    """
    Compute SHAP for ONE (best) model across the 10 seeds and save the merged
    beeswarm plot + per-seed abs-SHAP table.

    estimator            : an unfitted estimator instance
    best_params_no_prefix: dict of the chosen hyperparameters WITHOUT the
                           '<model_key>__' prefix (e.g. {'max_depth':4,...})
    """
    os.makedirs(output_dir, exist_ok=True)
    df = load_data()

    all_shap_vals, all_pre_X, all_abs = [], [], []
    feature_names = None

    for seed in RANDOM_SEEDS:
        train_df, _ = make_split(df, seed)
        X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL]

        est = estimator
        if _has_random_state(est):
            est = est.set_params(random_state=seed)
        if best_params_no_prefix:
            est = est.set_params(**best_params_no_prefix)

        pipe = make_pipeline(est, model_key)
        pipe.fit(X_train, y_train)

        pre = pipe.named_steps["pre"]
        pre_X = pre.transform(X_train)
        if feature_names is None:
            feature_names = list(pre.get_feature_names_out(FEATURE_COLS))

        vals = _make_explainer_and_values(model_key, pipe.named_steps[model_key], pre_X)

        all_shap_vals.append(vals)
        all_pre_X.append(pre_X)
        abs_row = pd.DataFrame([np.abs(vals).mean(axis=0)], columns=feature_names)
        abs_row["random_state"] = seed
        all_abs.append(abs_row)

    pd.concat(all_abs, ignore_index=True).to_excel(
        os.path.join(output_dir, f"{model_key}_abs_SHAP_all_seeds.xlsx"), index=False)

    merged_vals = np.vstack(all_shap_vals)
    merged_X = np.vstack(all_pre_X)
    shap.summary_plot(merged_vals, merged_X, feature_names=feature_names, show=False)
    plt.title(f"SHAP Summary — {model_key} (all seeds combined)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{model_key}_SHAP_summary_beeswarm_all_seeds.png"), dpi=200)
    plt.close()

    print(f"\n=== SHAP ({model_key}) ===")
    print(f"  explainer: {'TreeExplainer' if model_key in TREE_MODELS else 'KernelExplainer'}")
    print(f"  saved abs-SHAP table + merged beeswarm to {output_dir}")
    return feature_names
