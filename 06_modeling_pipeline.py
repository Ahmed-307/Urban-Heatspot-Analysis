"""Predictive and explanatory modeling pipeline for Augsburg grid data."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd


def load_features(csv_path: Path, spatial_gpkg: Path) -> pd.DataFrame:
    print("Loading analysis dataset...")
    df = pd.read_csv(csv_path)

    if "grid_id" not in df.columns:
        raise ValueError("Expected 'grid_id' in final_analysis_dataset.csv.")

    if spatial_gpkg.exists():
        try:
            import geopandas as gpd

            grid = gpd.read_file(spatial_gpkg, columns=["grid_id", "geometry"])
            grid["x"] = grid.geometry.centroid.x
            grid["y"] = grid.geometry.centroid.y
            df = df.merge(grid[["grid_id", "x", "y"]], on="grid_id", how="left")
        except Exception as exc:
            print(f"Warning: failed to load spatial centroids: {exc}")

    return df


def resolve_target_column(df: pd.DataFrame) -> str:
    if "mean_lst" in df.columns:
        return "mean_lst"
    if "lst_mean" in df.columns:
        return "lst_mean"
    raise ValueError("Target column 'mean_lst' or 'lst_mean' not found.")


def build_feature_sets() -> Dict[str, List[str]]:
    return {
        "A": ["built_up_share", "transport_share", "agriculture_share"],
        "B": ["built_up_share", "transport_share", "agriculture_share", "ndvi_mean"],
        "C": [
            "built_up_share",
            "transport_share",
            "agriculture_share",
            "ndvi_mean",
            "dsm_mean_height",
            "dsm_height_std",
        ],
        "D": [
            "built_up_share",
            "transport_share",
            "agriculture_share",
            "ndvi_mean",
            "dsm_mean_height",
            "dsm_height_std",
            "svf_proxy",
            "dist_to_water",
        ],
    }


def prepare_targets(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    df = df.copy()
    threshold = df[target_col].quantile(0.8)
    df["heat_hotspot"] = (df[target_col] >= threshold).astype(int)
    return df


def spatial_block_split(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if "x" not in df.columns or df["x"].isna().all():
        raise ValueError("Missing coordinate data for spatial split.")

    median_x = df["x"].median()
    train = df[df["x"] <= median_x].copy()
    test = df[df["x"] > median_x].copy()

    if train.empty or test.empty:
        raise ValueError("Spatial split produced an empty train or test set.")

    print(f"Spatial split median X: {median_x:.2f}")
    print(f"Train size: {len(train)} | Test size: {len(test)}")
    return train, test


def train_rf_regressor(
    X_train: pd.DataFrame, y_train: pd.Series
):
    from sklearn.ensemble import RandomForestRegressor

    model = RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        max_depth=None,
    )
    model.fit(X_train, y_train)
    return model


def train_lgbm_classifier(
    X_train: pd.DataFrame, y_train: pd.Series
):
    try:
        from lightgbm import LGBMClassifier
    except Exception as exc:
        raise ImportError(f"LightGBM is not available: {exc}")

    model = LGBMClassifier(
        n_estimators=400,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_regression(model, X_test, y_test) -> Dict[str, float]:
    from sklearn.metrics import mean_absolute_error, r2_score

    preds = model.predict(X_test)
    return {
        "r2": float(r2_score(y_test, preds)),
        "mae": float(mean_absolute_error(y_test, preds)),
    }


def evaluate_classification(model, X_test, y_test) -> Dict[str, float]:
    from sklearn.metrics import precision_score, recall_score, f1_score

    preds = model.predict(X_test)
    return {
        "precision": float(precision_score(y_test, preds, zero_division=0)),
        "recall": float(recall_score(y_test, preds, zero_division=0)),
        "f1": float(f1_score(y_test, preds, zero_division=0)),
    }


def save_model(model, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def main() -> int:
    csv_path = Path(r"data\processed\final_analysis_dataset.csv")
    spatial_gpkg = Path(r"data\processed\final_spatial_grid.gpkg")
    output_dir = Path(r"output")

    if not csv_path.exists():
        print("Error: final_analysis_dataset.csv not found. Run step 5 first.")
        return 1

    try:
        df = load_features(csv_path, spatial_gpkg)
    except Exception as exc:
        print(f"Error: {exc}")
        return 1

    target_col = resolve_target_column(df)

    feature_sets = build_feature_sets()
    all_features = sorted({feat for feats in feature_sets.values() for feat in feats})

    required_cols = [target_col] + all_features
    df = df.dropna(subset=required_cols).copy()
    if df.empty:
        print("Error: no rows remaining after NaN filtering.")
        return 1

    df = prepare_targets(df, target_col)

    try:
        train_df, test_df = spatial_block_split(df)
    except Exception as exc:
        print(f"Error: {exc}")
        return 1

    metrics_rows = []

    for label, features in feature_sets.items():
        print(f"\nTraining Model {label}...")
        X_train = train_df[features]
        X_test = test_df[features]

        y_train_reg = train_df[target_col]
        y_test_reg = test_df[target_col]
        y_train_cls = train_df["heat_hotspot"]
        y_test_cls = test_df["heat_hotspot"]

        rf_model = train_rf_regressor(X_train, y_train_reg)
        rf_metrics = evaluate_regression(rf_model, X_test, y_test_reg)

        try:
            lgbm_model = train_lgbm_classifier(X_train, y_train_cls)
            lgbm_metrics = evaluate_classification(lgbm_model, X_test, y_test_cls)
        except ImportError as exc:
            print(exc)
            lgbm_model = None
            lgbm_metrics = {"precision": np.nan, "recall": np.nan, "f1": np.nan}

        save_model(rf_model, output_dir / f"model_{label}_rf_regressor.joblib")
        if lgbm_model is not None:
            save_model(lgbm_model, output_dir / f"model_{label}_lgbm_classifier.joblib")

        metrics_rows.append(
            {
                "model": label,
                "rf_r2": rf_metrics["r2"],
                "rf_mae": rf_metrics["mae"],
                "lgbm_precision": lgbm_metrics["precision"],
                "lgbm_recall": lgbm_metrics["recall"],
                "lgbm_f1": lgbm_metrics["f1"],
            }
        )

        print(
            f"Model {label} | RF R2: {rf_metrics['r2']:.3f} | RF MAE: {rf_metrics['mae']:.3f} | "
            f"LGBM Precision: {lgbm_metrics['precision']:.3f} | Recall: {lgbm_metrics['recall']:.3f} | F1: {lgbm_metrics['f1']:.3f}"
        )

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_path = output_dir / "model_metrics.csv"
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(metrics_path, index=False)

    print("\nModel comparison table:")
    print(metrics_df.to_string(index=False))
    print(f"\nSaved metrics to {metrics_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
