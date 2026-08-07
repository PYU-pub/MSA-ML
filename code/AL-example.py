import os

import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, DotProduct, WhiteKernel, ConstantKernel as C, ExpSineSquared
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error


# --------------------------
# 1. Load data from Excel files
# --------------------------
train_data = pd.read_excel("data/AL-seed.xlsx")
test_data = pd.read_excel("data/AL-test.xlsx")
pool_data = pd.read_excel("data/AL-pool.xlsx")

# --------------------------
# 2. Define features and target variable
# --------------------------
features = ["base_type", "pore", "matrix", "water_rentention", "BET", "Vp", "N%", "FG", "IE-capacity",
            "anion", "anion_charge", "anion-pKa", "T", "water_concentration", "Cini", "M/V"]
target = 'Qe'

# Specify categorical features for one-hot encoding
categorical_features = ["base_type", "pore", "matrix", "FG", "anion"]
# Remaining features are treated as numerical
numerical_features = [f for f in features if f not in categorical_features]

# --------------------------
# 3. Preprocess data
#    - One-hot encode categorical features
#    - Standardize numerical features using scaler fit on training data only
#    - Concatenate into final feature matrix
# --------------------------

# Fit scaler on training data only to prevent data leakage
scaler = StandardScaler()
scaler.fit(train_data[numerical_features])

# Fit one-hot encoder on training data and reindex all datasets to ensure consistent columns
train_cat = pd.get_dummies(train_data[categorical_features], drop_first=False)
test_cat = pd.get_dummies(test_data[categorical_features], drop_first=False).reindex(columns=train_cat.columns,
                                                                                     fill_value=0)
pool_cat = pd.get_dummies(pool_data[categorical_features], drop_first=False).reindex(columns=train_cat.columns,
                                                                                     fill_value=0)


def preprocess_data(df, cat_encoded, num_feats, fitted_scaler):
    """
    Preprocess a dataset using a pre-fitted scaler and pre-encoded categorical columns.

    Parameters:
        df: raw DataFrame
        cat_encoded: one-hot encoded categorical DataFrame (aligned to training columns)
        num_feats: list of numerical feature names
        fitted_scaler: StandardScaler fitted on training data

    Returns:
        Preprocessed feature DataFrame
    """
    df_num = pd.DataFrame(
        fitted_scaler.transform(df[num_feats]),
        columns=num_feats,
        index=df.index
    )
    return pd.concat([df_num, cat_encoded], axis=1)


# Apply preprocessing to training, test, and pool datasets
X_train = preprocess_data(train_data, train_cat, numerical_features, scaler)
y_train = train_data[target]

X_test = preprocess_data(test_data, test_cat, numerical_features, scaler)
y_test = test_data[target]

X_pool = preprocess_data(pool_data, pool_cat, numerical_features, scaler)

# --------------------------
# 4. Define candidate kernel functions for GPR
# --------------------------
kernel_options = [
    # Matern kernel
    C(1.0, (1e-3, 1e3)) * Matern(length_scale=1.0, length_scale_bounds=(1e-3, 1e3), nu=2),
    # RBF kernel
    C(1.0, (1e-5, 1e5)) * RBF(1.0, (1e-3, 1e3)),
    # Dot product kernel with white noise
    C(1.0, (1e-4, 1e4)) * DotProduct() + WhiteKernel(noise_level=1),
    # Periodic kernel
    C(1.0, (1e-2, 1e2)) * ExpSineSquared(length_scale=1.0, periodicity=3.0,
                                         length_scale_bounds=(1e-2, 1e2), periodicity_bounds=(1.0, 10.0))
]

# --------------------------
# 5. Configure Gaussian Process Regressor and GridSearchCV
# --------------------------
gpr = GaussianProcessRegressor(n_restarts_optimizer=10)
param_grid = {
    'kernel': kernel_options,
    'alpha': [1e-5, 1e-4, 1e-3, 1e-2, 1, 1e1, 1e2, 1e3]
}
grid_search = GridSearchCV(gpr, param_grid, cv=3, scoring='r2', n_jobs=-1)

# --------------------------
# 6. Train the model
# --------------------------
grid_search.fit(X_train, y_train)

print("Best parameters:", grid_search.best_params_)
print("Best cross-validation R2 score:", grid_search.best_score_)

best_gpr = grid_search.best_estimator_
best_params = grid_search.best_params_

# --------------------------
# 7. Model evaluation
# --------------------------
# Evaluate on training set
y_train_pred = best_gpr.predict(X_train)
train_r2 = r2_score(y_train, y_train_pred)
train_rmse = root_mean_squared_error(y_train, y_train_pred)
train_mae = mean_absolute_error(y_train, y_train_pred)

# Evaluate on test set
y_test_pred = best_gpr.predict(X_test)
test_r2 = r2_score(y_test, y_test_pred)
test_rmse = root_mean_squared_error(y_test, y_test_pred)
test_mae = mean_absolute_error(y_test, y_test_pred)

# Predict on pool data and retrieve uncertainty estimates
pool_predictions, pool_std = best_gpr.predict(X_pool, return_std=True)
pool_data["Predicted"] = pool_predictions
pool_data["Uncertainty"] = pool_std

# Save pool predictions to Excel (preserving original row order)
output_dir = "results/AL-example"
os.makedirs(output_dir, exist_ok=True)
pool_data.to_excel(os.path.join(output_dir, "pool_predictions.xlsx"), index=False)

print(f"Best Hyperparameters: {best_params}")
print(f"Training  -> R2: {train_r2:.4f}, RMSE: {train_rmse:.4f}, MAE: {train_mae:.4f}")
print(f"Testing   -> R2: {test_r2:.4f}, RMSE: {test_rmse:.4f}, MAE: {test_mae:.4f}")
