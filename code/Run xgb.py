"""
run_xgb.py  —  thin model script for XGBoost.
"""

import xgboost as xgb
import common as C

MODEL_KEY = "xgb"
OUTPUT_DIR = "results/XGB"

estimator = xgb.XGBRegressor(objective="reg:squarederror", verbosity=0,
                             n_jobs=-1, tree_method="auto")

param_dist = {
    "xgb__n_estimators":     [100, 150, 200, 220, 250, 270, 300, 320, 350],
    "xgb__max_depth":        [2, 3, 4, 5, 6],
    "xgb__learning_rate":    [0.04, 0.05, 0.06, 0.07, 0.08],
    "xgb__min_child_weight": [4, 5, 6, 7, 9, 10, 11, 12],
    "xgb__subsample":        [0.6, 0.7, 0.8],
    "xgb__colsample_bytree": [0.4, 0.5, 0.6, 0.7, 0.8],
    "xgb__reg_alpha":        [0.5, 1, 3, 5],
    "xgb__reg_lambda":       [0.5, 1, 3, 5],
}

if __name__ == "__main__":
    C.run_model(estimator, param_dist, MODEL_KEY, OUTPUT_DIR)
