"""Attach Urban Atlas land-cover shares to the 100m grid."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import geopandas as gpd
import pandas as pd
import numpy as np


def load_urban_atlas(path: Path) -> gpd.GeoDataFrame:
    print("Loading Urban Atlas layer...")
    gdf = gpd.read_file(path)
    if gdf.empty:
        raise ValueError("Urban Atlas layer is empty.")
    if gdf.crs is None:
        raise ValueError("Urban Atlas CRS is undefined.")
    return gdf


def load_grid(path: Path) -> gpd.GeoDataFrame:
    print("Loading analysis grid...")
    gdf = gpd.read_file(path)
    if gdf.empty:
        raise ValueError("Grid layer is empty.")
    if gdf.crs is None:
        raise ValueError("Grid CRS is undefined.")
    return gdf


def get_landcover_mapping() -> Dict[str, str]:
    # Map Urban Atlas class_2021 values into 5 functional categories.
    # Edit this dictionary if your dataset uses different class labels.
    return {
        "Continuous urban fabric (S.L. : > 80%)": "built_up",
        "Discontinuous dense urban fabric (S.L. : 50% -  80%)": "built_up",
        "Discontinuous medium density urban fabric (S.L. : 30% - 50%)": "built_up",
        "Discontinuous low density urban fabric (S.L. : 10% - 30%)": "built_up",
        "Discontinuous very low density urban fabric (S.L. : < 10%)": "built_up",
        "Industrial, commercial, public, military and private units": "built_up",
        "Isolated structures": "built_up",
        "Construction sites": "built_up",
        "Land without current use": "built_up",
        "Mineral extraction and dump sites": "built_up",
        "Fast transit roads and associated land": "transport",
        "Other roads and associated land": "transport",
        "Railways and associated land": "transport",
        "Airports": "transport",
        "Green urban areas (Public access)": "green",
        "Green urban areas (Private access)": "green",
        "Green urban areas (Unknown access conditions)": "green",
        "Sports and leisure facilities": "green",
        "Forests": "green",
        "Herbaceous vegetation associations (natural grassland, moors...)": "green",
        "Open spaces with little or no vegetation (beaches, dunes, bare rocks, glaciers)": "green",
        "Arable land (annual crops)": "agriculture",
        "Pastures": "agriculture",
        "Water": "water",
        "Wetlands": "water",
    }


def remap_landcover(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if "class_2021" not in gdf.columns:
        raise ValueError("Urban Atlas layer must include a 'class_2021' column.")

    mapping = get_landcover_mapping()
    gdf = gdf.copy()
    gdf["lc_group"] = gdf["class_2021"].map(mapping)

    missing = gdf[gdf["lc_group"].isna()]["class_2021"].unique().tolist()
    if missing:
        missing_sorted = ", ".join(sorted(map(str, missing))[:10])
        print("Error: unmapped land-cover classes found.")
        print(f"Examples: {missing_sorted}")
        raise ValueError("Please update the mapping to cover all classes.")

    return gdf


def intersect_with_grid(ua: gpd.GeoDataFrame, grid: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    print("Intersecting land cover with grid...")
    if ua.crs != grid.crs:
        ua = ua.to_crs(grid.crs)
    return gpd.overlay(ua, grid[["grid_id", "geometry"]], how="intersection")


def compute_shares(intersections: gpd.GeoDataFrame) -> pd.DataFrame:
    print("Computing area shares...")
    intersections = intersections.copy()
    intersections["area_m2"] = intersections.geometry.area

    summary = (
        intersections.groupby(["grid_id", "lc_group"], as_index=False)["area_m2"].sum()
    )
    summary["share"] = summary["area_m2"] / 10000.0

    pivot = summary.pivot(index="grid_id", columns="lc_group", values="share")
    pivot = pivot.rename(
        columns={
            "built_up": "built_up_share",
            "transport": "transport_share",
            "green": "green_share",
            "agriculture": "agriculture_share",
            "water": "water_share",
        }
    )
    pivot = pivot.reset_index()
    return pivot


def attach_shares(grid: gpd.GeoDataFrame, shares: pd.DataFrame) -> gpd.GeoDataFrame:
    print("Joining shares to grid...")
    grid = grid.copy()
    merged = grid.merge(shares, on="grid_id", how="left")

    share_cols = [
        "built_up_share",
        "transport_share",
        "green_share",
        "agriculture_share",
        "water_share",
    ]
    for col in share_cols:
        if col not in merged.columns:
            merged[col] = np.nan

    return merged


def main() -> int:
    ua_path = Path(r"CLMS_UA_LCU_S2021_V025ha_DE033L1_AUGSBURG_03035_V01_R01_20250418.fgb")
    grid_path = Path(r"data\processed\grid_with_rasters.gpkg")
    output_path = Path(r"data\processed\grid_with_landcover.gpkg")

    if not ua_path.exists():
        candidates = list(Path.cwd().glob("*.fgb"))
        if len(candidates) == 1:
            ua_path = candidates[0]
            print("Default Urban Atlas file not found. Using the only .fgb in the project folder.")
        else:
            print("Error: Urban Atlas file not found.")
            if candidates:
                print("Available .fgb files:")
                for item in candidates:
                    print(f" - {item}")
            return 1
    if not grid_path.exists():
        print("Error: grid_with_rasters.gpkg not found. Run step 3 first.")
        return 1

    try:
        ua = load_urban_atlas(ua_path)
        grid = load_grid(grid_path)
    except Exception as exc:
        print(f"Error: {exc}")
        return 1

    try:
        ua = remap_landcover(ua)
    except Exception as exc:
        print(f"Error: {exc}")
        return 1

    intersections = intersect_with_grid(ua, grid)
    shares = compute_shares(intersections)
    grid_out = attach_shares(grid, shares)

    print("Saving grid with land-cover shares...")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    grid_out.to_file(output_path, layer="grid_with_landcover", driver="GPKG")

    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
