import pandas as pd
import numpy as np
import os
import re
import ast
from collections import Counter

from sklearn.model_selection import KFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, root_mean_squared_error
from xgboost import XGBRegressor
import shap

# ========= File paths =========
file_path = "data/AL-pred-no-sort.xlsx"
output_dir = "results/AL-uncertainty-SHAP"
os.makedirs(output_dir, exist_ok=True)

# ========= Load data =========
df = pd.read_excel(file_path)

# ========= Define features and target =========
# Target here is the GPR-predicted uncertainty, not CO2 capture capacity
# XGBoost is used as a surrogate model to identify which features drive uncertainty
features = [
    "base_type", "pore", "matrix", "water_rentention", "BET", "Vp", "N%", "FG", "IE-capacity",
    "anion", "anion_charge", "anion-pKa", "T", "water_concentration", "Cini", "M/V"
]
target = "Uncertainty"

categorical_features = ["base_type", "pore", "matrix", "FG", "anion"]
numerical_features = [f for f in features if f not in categorical_features]

X = df[features]
y = df[target]

# ========= Build preprocessor =========
# One-hot encode categorical features; standardize numerical features
preprocessor = ColumnTransformer([
    ("onehot", OneHotEncoder(sparse_output=False, handle_unknown='ignore'), categorical_features),
    ("scale", StandardScaler(), numerical_features)
])

# ========= Outer 5-fold cross-validation =========
outer_cv = KFold(n_splits=5, shuffle=True, random_state=42)
cv_results = []
best_param_list = []

# ========= Hyperparameter search space =========
param_grid = {
    "reg__n_estimators": [100, 200, 300, 400, 500],
    "reg__max_depth": [2, 3, 4, 5, 6],
    "reg__learning_rate": [0.01, 0.03, 0.05, 0.07, 0.1],
    "reg__subsample": [0.6, 0.8, 1.0],
    "reg__colsample_bytree": [0.6, 0.8, 1.0],
    "reg__reg_alpha": [0, 0.1, 1, 10],
    "reg__reg_lambda": [0, 0.1, 1, 10],
    "reg__min_child_weight": [1, 3, 5, 10]
}

for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X)):
    print(f"\n=== Outer Fold {fold_idx+1}/5 ===")

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    # Build pipeline: preprocessor + XGBoost regressor
    model = XGBRegressor(objective="reg:squarederror", random_state=42)
    pipeline = Pipeline(steps=[
        ("pre", preprocessor),
        ("reg", model)
    ])

    # Inner 5-fold RandomizedSearchCV for hyperparameter tuning
    inner_cv = KFold(n_splits=5, shuffle=True, random_state=42)
    random_search = RandomizedSearchCV(
        pipeline,
        param_distributions=param_grid,
        n_iter=100,       # Sample 100 hyperparameter combinations
        cv=inner_cv,
        scoring='neg_root_mean_squared_error',
        n_jobs=-1,
        random_state=42
    )
    random_search.fit(X_train, y_train)

    # Evaluate best model on the outer test fold
    best_pipeline = random_search.best_estimator_
    y_pred = best_pipeline.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)

    # Record results for this fold
    best_params = random_search.best_params_
    best_param_list.append(str(best_params))

    cv_results.append({
        "fold": fold_idx + 1,
        "best_params": str(best_params),
        "R2_score": r2,
        "RMSE": rmse
    })
    print(f"  R2: {r2:.4f}, RMSE: {rmse:.4f}")

# ========= Save cross-validation results =========
cv_df = pd.DataFrame(cv_results)
cv_df.to_excel(os.path.join(output_dir, "cv_summary_scores.xlsx"), index=False)
print("\nSaved cross-validation R2/RMSE summary.")

# ========= Identify most frequently selected hyperparameter combination =========
most_common_params_str, _ = Counter(best_param_list).most_common(1)[0]
# Use ast.literal_eval instead of eval() for safe string-to-dict conversion
most_common_params = ast.literal_eval(most_common_params_str)
print(f"\nMost common best params across folds:\n{most_common_params}")

# ========= Train final model on full dataset using most common hyperparameters =========
# Strip the "reg__" prefix to pass parameters directly to XGBRegressor
xgb_final_params = {k.replace("reg__", ""): v for k, v in most_common_params.items()}
final_model = XGBRegressor(objective="reg:squarederror", random_state=42, **xgb_final_params)

final_pipeline = Pipeline(steps=[
    ("pre", preprocessor),
    ("reg", final_model)
])
final_pipeline.fit(X, y)

# ========= Compute SHAP values on the full dataset =========
# Transform features using the fitted preprocessor before passing to SHAP
X_pre = final_pipeline.named_steps["pre"].transform(X)
feature_names = final_pipeline.named_steps["pre"].get_feature_names_out()

explainer = shap.Explainer(final_pipeline.named_steps["reg"])
shap_values = explainer(X_pre)
mean_abs_shap = np.abs(shap_values.values).mean(axis=0)

# ========= Map encoded feature names back to original raw feature names =========
raw_features = []
for name in feature_names:
    match = re.match(r'(onehot|scale)__([a-zA-Z0-9_]+)', name)
    if match:
        raw_features.append(match.group(2))
    else:
        raw_features.append(name)

# ========= Save SHAP summary table =========
shap_df = pd.DataFrame({
    "feature": feature_names,
    "mean_abs_SHAP": mean_abs_shap,
    "raw_feature": raw_features
})
shap_df.to_excel(os.path.join(output_dir, "final_mean_abs_SHAP.xlsx"), index=False)
print("Saved final SHAP values.")