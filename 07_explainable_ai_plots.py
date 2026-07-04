"""Explainable AI plots and diagnostic maps for Augsburg urban climate analysis."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import joblib
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import TwoSlopeNorm


FEATURES_MODEL_D: List[str] = [
    "built_up_share",
    "transport_share",
    "agriculture_share",
    "ndvi_mean",
    "dsm_mean_height",
    "dsm_height_std",
    "svf_proxy",
    "dist_to_water",
]


def load_spatial_data(path: Path) -> gpd.GeoDataFrame:
    print("Loading spatial grid...")
    gdf = gpd.read_file(path)
    if gdf.empty:
        raise ValueError("Spatial grid is empty.")
    if gdf.crs is None:
        raise ValueError("Spatial grid CRS is undefined.")
    return gdf


def resolve_target_column(gdf: gpd.GeoDataFrame) -> str:
    if "mean_lst" in gdf.columns:
        return "mean_lst"
    if "lst_mean" in gdf.columns:
        return "lst_mean"
    raise ValueError("Target column 'mean_lst' or 'lst_mean' not found.")


def spatial_test_split(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    gdf = gdf.copy()
    gdf["x"] = gdf.geometry.centroid.x
    median_x = gdf["x"].median()
    test = gdf[gdf["x"] > median_x].copy()
    if test.empty:
        raise ValueError("Spatial test set is empty after split.")
    print(f"Spatial split median X: {median_x:.2f}")
    return test


def plot_shap_beeswarm(model, X: pd.DataFrame, output_path: Path) -> None:
    try:
        import shap
    except Exception as exc:
        raise ImportError(f"shap is required for SHAP plots: {exc}")

    print("Computing SHAP values...")
    explainer = shap.TreeExplainer(model)

    if len(X) > 5000:
        X_sample = X.sample(5000, random_state=42)
    else:
        X_sample = X

    shap_values = explainer.shap_values(X_sample)

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_sample, show=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def add_scale_bar(ax, length_m: float, location: str = "lower left") -> None:
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    x_range = x_max - x_min
    y_range = y_max - y_min

    if location == "lower left":
        x_start = x_min + x_range * 0.05
        y_start = y_min + y_range * 0.05
    else:
        x_start = x_max - x_range * 0.25
        y_start = y_min + y_range * 0.05

    x_end = x_start + length_m
    ax.plot([x_start, x_end], [y_start, y_start], color="black", linewidth=3)
    ax.text(
        x_start,
        y_start + y_range * 0.015,
        f"{int(length_m)} m",
        fontsize=9,
        color="black",
    )


def add_north_arrow(ax) -> None:
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    x_pos = x_max - (x_max - x_min) * 0.08
    y_pos = y_min + (y_max - y_min) * 0.12

    ax.annotate(
        "N",
        xy=(x_pos, y_pos + (y_max - y_min) * 0.08),
        xytext=(x_pos, y_pos),
        arrowprops={"facecolor": "black", "width": 3, "headwidth": 10},
        ha="center",
        va="center",
        fontsize=12,
        color="black",
    )


def plot_residual_map(gdf: gpd.GeoDataFrame, output_path: Path) -> None:
    print("Plotting residual diagnostics map...")
    sns.set_theme(style="white")
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    vmin = float(np.nanmin(gdf["lst_residual"]))
    vmax = float(np.nanmax(gdf["lst_residual"]))
    norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)

    fig, ax = plt.subplots(figsize=(10, 8))
    gdf.plot(
        ax=ax,
        column="lst_residual",
        cmap="coolwarm",
        norm=norm,
        edgecolor="none",
        linewidth=0.05,
        legend=True,
        legend_kwds={"label": "Prediction Residual Error (°C: Actual - Predicted)", "shrink": 0.7},
    )

    fig.suptitle(
        "Spatial Error Analysis: Model Predictions vs. Actual Landsat LST",
        fontsize=14,
        fontweight="bold",
        x=0.5,
        ha="center",
    )
    ax.set_title(
        "Evaluated strictly on the unseen Augsburg Spatial Test Block",
        fontsize=10,
        pad=20,
        loc="center",
    )

    formatter = FuncFormatter(lambda x, _: f"{int(x):,}")
    ax.xaxis.set_major_formatter(formatter)
    ax.yaxis.set_major_formatter(formatter)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.grid(True, linestyle="--", alpha=0.3, color="gray")
    ax.set_axisbelow(True)

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    minx, miny, maxx, maxy = gdf.total_bounds
    padding = 800
    ax.set_xlim(minx - padding, maxx + padding)
    ax.set_ylim(miny - padding, maxy + padding)

    extent_width = gdf.total_bounds[2] - gdf.total_bounds[0]
    scale_length = max(500, int(round(extent_width * 0.1 / 500) * 500))
    add_scale_bar(ax, scale_length)
    add_north_arrow(ax)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(bottom=0.2, left=0.15, right=0.98, top=0.9)
    plt.savefig(output_path, dpi=300)
    plt.close()


def write_research_summary(
    metrics_path: Path, model, output_path: Path
) -> None:
    metrics = pd.read_csv(metrics_path)

    rf_metrics = metrics[["model", "rf_r2"]].sort_values("model")
    r2_values = dict(zip(rf_metrics["model"], rf_metrics["rf_r2"]))

    importances = pd.Series(model.feature_importances_, index=FEATURES_MODEL_D)
    surface_features = ["built_up_share", "transport_share", "agriculture_share", "ndvi_mean"]
    urban_form_features = ["dsm_mean_height", "dsm_height_std", "svf_proxy", "dist_to_water"]

    surface_importance = float(importances[surface_features].sum())
    form_importance = float(importances[urban_form_features].sum())

    best_r2 = max(r2_values.values())
    r2_improvement = best_r2 - r2_values.get("A", best_r2)

    if form_importance > surface_importance:
        dominant = "urban-form characteristics"
    else:
        dominant = "surface characteristics"

    lines = [
        "Research question: Which factors explain urban heat hotspots better: surface characteristics or urban-form characteristics?",
        "",
        f"Model performance improved from R2={r2_values.get('A', np.nan):.3f} (Model A) to R2={best_r2:.3f} (best model), an increase of {r2_improvement:.3f} as more urban-form variables were added.",
        f"Feature importance balance in Model D favors {dominant} (surface total={surface_importance:.3f}, urban-form total={form_importance:.3f}).",
        "",
        "Conclusion: The combined evidence from R2 gains across model tiers and the Model D feature importance profile indicates that",
        f"{dominant} provide stronger explanatory power for urban heat hotspots in Augsburg, with surface features still contributing meaningful signal.",
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    spatial_path = Path(r"data\processed\final_spatial_grid.gpkg")
    model_path = Path(r"output\model_D_rf_regressor.joblib")
    metrics_path = Path(r"output\model_metrics.csv")

    if not spatial_path.exists():
        print("Error: final_spatial_grid.gpkg not found. Run step 5 first.")
        return 1
    if not model_path.exists():
        print("Error: model_D_rf_regressor.joblib not found. Run step 6 first.")
        return 1
    if not metrics_path.exists():
        print("Error: model_metrics.csv not found. Run step 6 first.")
        return 1

    try:
        gdf = load_spatial_data(spatial_path)
    except Exception as exc:
        print(f"Error: {exc}")
        return 1

    target_col = resolve_target_column(gdf)

    for feature in FEATURES_MODEL_D:
        if feature not in gdf.columns:
            print(f"Error: missing feature column '{feature}'.")
            return 1

    gdf = gdf.dropna(subset=FEATURES_MODEL_D + [target_col]).copy()

    test_gdf = spatial_test_split(gdf)
    X_test = test_gdf[FEATURES_MODEL_D]
    y_test = test_gdf[target_col]

    model = joblib.load(model_path)

    print("Generating SHAP plot...")
    try:
        plot_shap_beeswarm(model, X_test, Path(r"output\plots\shap_feature_importance.png"))
    except ImportError as exc:
        print(f"Error: {exc}")
        return 1

    print("Computing residuals...")
    preds = model.predict(X_test)
    test_gdf["lst_residual"] = y_test.values - preds

    plot_residual_map(test_gdf, Path(r"output\maps\lst_residuals_map.png"))

    print("Writing research summary...")
    write_research_summary(metrics_path, model, Path(r"output\research_question_answer.txt"))

    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
