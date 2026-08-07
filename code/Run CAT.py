"""
run_cat.py  —  thin model script for CatBoost.
Uses the SHARED one-hot Pipeline (like the other four models) for comparability.
"""

from catboost import CatBoostRegressor
import common as C

MODEL_KEY = "cat"
OUTPUT_DIR = "results/CAT"

estimator = CatBoostRegressor(loss_function="RMSE", verbose=0, allow_writing_files=False)

param_dist = {
    "cat__iterations":         [100, 150, 200, 220, 250, 270, 300],
    "cat__depth":              [2, 3, 4, 5],
    "cat__learning_rate":      [0.03, 0.04, 0.05, 0.06],
    "cat__l2_leaf_reg":        [10, 12, 14, 16],
    "cat__random_strength":    [7, 9, 10, 13],
    "cat__bagging_temperature":[7, 9, 10, 13],
    "cat__rsm":                [0.3, 0.4, 0.5, 0.6, 0.7],
}

if __name__ == "__main__":
    C.run_model(estimator, param_dist, MODEL_KEY, OUTPUT_DIR)
