"""
run_rf.py  —  thin model script. Only the estimator + param_dist live here.
Everything else (data, split, grouped CV, preprocessing, evaluation) comes from common.py.

"""

from sklearn.ensemble import RandomForestRegressor
import common as C

MODEL_KEY = "rf"
OUTPUT_DIR = "results/RF"

estimator = RandomForestRegressor(random_state=0)

# NOTE: keys are prefixed with "<MODEL_KEY>__" because the estimator sits in a Pipeline.
param_dist = {
    "rf__n_estimators":      [50, 100, 120, 150, 180, 200, 250],
    "rf__max_depth":         [2, 3, 4, 5, 6],
    "rf__min_samples_split": [4, 5, 6, 7, 8, 9, 10],
    "rf__min_samples_leaf":  [2, 3, 4, 5],
    "rf__max_features":      ["sqrt", 0.5, 0.7],
}

if __name__ == "__main__":
    C.run_model(estimator, param_dist, MODEL_KEY, OUTPUT_DIR)


