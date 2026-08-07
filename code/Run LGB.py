"""
run_lgb.py  —  thin model script for LightGBM.
This is the best model, so the SHAP call is shown active at the bottom.
"""

import lightgbm as lgb
import common as C

MODEL_KEY = "lgb"
OUTPUT_DIR = "results/LGB"

estimator = lgb.LGBMRegressor(objective="regression", n_jobs=-1, verbose=-1)

param_dist = {
    "lgb__n_estimators":     [50, 100, 120, 150, 180, 200, 220, 250, 300],
    "lgb__max_depth":        [3, 4, 5, 6],
    "lgb__learning_rate":    [0.03, 0.05, 0.07, 0.08],
    "lgb__min_child_samples":[6, 8, 10, 12],
    "lgb__subsample":        [0.6, 0.7, 0.8, 0.9],
    "lgb__colsample_bytree": [0.4, 0.6, 0.8],
    "lgb__reg_alpha":        [0.5, 1, 3],
    "lgb__reg_lambda":       [0.1, 0.5, 1, 3, 5],
}

if __name__ == "__main__":
    C.run_model(estimator, param_dist, MODEL_KEY, OUTPUT_DIR)

    # ---- Best-model extras  ----
    C.run_naive_baselines(group_keys=("anion-pKa", "FG", "anion"))


    # Fill in the chosen hyperparameters from the results file:
    BEST = {
        "subsample": 0.8, "reg_lambda": 3, "reg_alpha": 0.5,
       "n_estimators": 150, "min_child_samples": 6, "max_depth": 6,
        "learning_rate": 0.07, "colsample_bytree": 0.8,
    }
    C.compute_learning_curve(
        lgb.LGBMRegressor(objective="regression", verbose=-1),
        BEST, MODEL_KEY, OUTPUT_DIR)
    C.run_shap(lgb.LGBMRegressor(objective="regression", verbose=-1), BEST, MODEL_KEY, OUTPUT_DIR)
    C.run_leave_one_resin_out(estimator, param_dist, MODEL_KEY, OUTPUT_DIR)  # set C.RESIN_COL first
