"""
run_mlp.py  —  thin model script for MLP.

"""

from sklearn.neural_network import MLPRegressor
import common as C

MODEL_KEY = "mlp"
OUTPUT_DIR = "results/MLP"

# single, consistent configuration (no re-instantiation with different settings later)
estimator = MLPRegressor(solver="adam", early_stopping=True,
                         max_iter=1000, n_iter_no_change=20)

param_dist = {
    "mlp__hidden_layer_sizes": [(32, 32), (64, 32), (64, 64), (128, 64),
                                (128, 128), (128, 64, 32), (64, 32, 16)],
    "mlp__activation":         ["relu", "tanh"],
    "mlp__alpha":              [0.0005, 0.001, 0.005, 0.01, 0.05],   # L2
    "mlp__learning_rate_init": [0.005, 0.01],
}

if __name__ == "__main__":
    C.run_model(estimator, param_dist, MODEL_KEY, OUTPUT_DIR)

