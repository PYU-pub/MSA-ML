import os

import numpy as np
import pandas as pd
import plotly.graph_objs as go
from scipy.interpolate import griddata
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


# ==== 1. Load data from Excel file ====
file_path = "data/AL-pred-no-sort.xlsx"
output_dir = "results/PCA-uncertainty-visualization"
os.makedirs(output_dir, exist_ok=True)

df = pd.read_excel(file_path)

# ==== 2. Define features ====
# Categorical and numerical feature columns
categorical_cols = ["resinID", "anion"]
numerical_cols = ["T", "water_concentration", "Cini"]

# ==== 3. Encode categorical features and standardize numerical features ====
# One-hot encode categorical features
df_cat_encoded = pd.get_dummies(df[categorical_cols], drop_first=False)

# Standardize numerical features
scaler = StandardScaler()
df_num_scaled = pd.DataFrame(
    scaler.fit_transform(df[numerical_cols]),
    columns=numerical_cols,
    index=df.index,
)

# Concatenate numerical and encoded categorical features
df_features = pd.concat([df_num_scaled, df_cat_encoded], axis=1)

# ==== 4. PCA dimensionality reduction ====
# Note: PCA is a deterministic algorithm; the random seed below does not affect
# PCA results but is kept here for consistency with other stochastic operations.
np.random.seed(100)

pca = PCA(n_components=2)
embedding = pca.fit_transform(df_features)

# ==== 5. Print explained variance ====
explained_var = pca.explained_variance_ratio_
print("PCA Explained Variance:")
print(f"  Component 1: {explained_var[0]:.4f} ({explained_var[0] * 100:.2f}%)")
print(f"  Component 2: {explained_var[1]:.4f} ({explained_var[1] * 100:.2f}%)")
print(f"  Total: {explained_var.sum():.4f} ({explained_var.sum() * 100:.2f}%)")

# Print feature loadings for each principal component
feature_names = df_features.columns
loadings = pca.components_
for i in range(len(loadings)):
    print(f"\n=== Component {i + 1} Loadings ===")
    for feat, val in zip(feature_names, loadings[i]):
        print(f"  {feat}: {val:.4f}")

# ==== 6. Plot 2D scatter of PCA-reduced data ====
scatter_fig = go.Figure(
    data=go.Scatter(
        x=embedding[:, 0],
        y=embedding[:, 1],
        mode="markers",
        marker=dict(color="blue", size=6, line=dict(width=1, color="black")),
    )
)
scatter_fig.update_layout(
    title="PCA Projection: Component 1 vs Component 2",
    xaxis_title="Component 1",
    yaxis_title="Component 2",
)
scatter_fig.write_html(os.path.join(output_dir, "pca_scatter.html"))
scatter_fig.show()

# ==== 7. Plot 3D response surface of uncertainty in PCA space ====
# Check that Uncertainty column exists
if "Uncertainty" not in df.columns:
    raise ValueError("Column 'Uncertainty' not found in the Excel file. Please check the data.")

# Extract PCA coordinates and uncertainty values
x = embedding[:, 0]
y = embedding[:, 1]
z = df["Uncertainty"].values

# Automatically compute grid bounds from data with a small margin
x_margin, y_margin = 0.5, 0.3
xi_range = np.linspace(x.min() - x_margin, x.max() + x_margin, 100)
yi_range = np.linspace(y.min() - y_margin, y.max() + y_margin, 100)
xi, yi = np.meshgrid(xi_range, yi_range)

# Interpolate uncertainty onto the grid using linear method
zi = griddata((x, y), z, (xi, yi), method="linear")
zi = np.clip(zi, a_min=0, a_max=z.max())

# Define axis ranges for the 3D plot
y_range = [yi.min() - 0.5, yi.max() + 0.3]

# Build 3D surface plot
surface = go.Surface(
    x=xi,
    y=yi,
    z=zi,
    colorscale="Viridis",
    cmin=0,
    cmax=0.55,
    colorbar=dict(title="Uncertainty"),
)

fig_3d = go.Figure(data=[surface])

# Highlight points from a specific experimental iteration (expID == 4)
# Note: update the expID value to match the iteration you wish to highlight.
target_exp_id = 4
mask_exp = df["expID"] == target_exp_id
x_exp = embedding[mask_exp, 0]
y_exp = embedding[mask_exp, 1]

scatter3d_exp = go.Scatter3d(
    x=x_exp,
    y=y_exp,
    z=z[mask_exp],
    mode="markers",
    marker=dict(color="red", size=2),
    name=f"expID = {target_exp_id}",
)
fig_3d.add_trace(scatter3d_exp)

fig_3d.update_layout(
    title="3D Response Surface: Uncertainty in PCA Space",
    scene=dict(
        xaxis_title="Component 1",
        yaxis_title="Component 2",
        zaxis_title="Uncertainty",
        yaxis=dict(range=y_range),
        zaxis=dict(range=[0, 1]),
    ),
)
fig_3d.write_html(os.path.join(output_dir, "pca_uncertainty_surface.html"))
fig_3d.show()

# ==== 8. Plot 2D heatmap of uncertainty in PCA space ====
# Generate full interpolation grid
xi_full = np.linspace(x.min() - x_margin, x.max() + x_margin, 100)
yi_full = np.linspace(y.min() - y_margin, y.max() + y_margin, 100)
xi_full, yi_full = np.meshgrid(xi_full, yi_full)

# Interpolate uncertainty onto the full grid
zi_full = griddata((x, y), z, (xi_full, yi_full), method="linear")
zi_full = np.clip(zi_full, a_min=0, a_max=z.max())

# Build 2D heatmap
heatmap = go.Heatmap(
    x=xi_full[0],
    y=yi_full[:, 0],
    z=zi_full,
    colorscale="Viridis",
    cmin=0,
    cmax=0.55,
    colorbar=dict(title="Uncertainty"),
)

fig_2d = go.Figure(data=[heatmap])
fig_2d.update_layout(
    title="2D Heatmap: Uncertainty in PCA Space",
    xaxis_title="Component 1",
    yaxis_title="Component 2",
)
fig_2d.write_html(os.path.join(output_dir, "pca_uncertainty_heatmap.html"))
fig_2d.show()
