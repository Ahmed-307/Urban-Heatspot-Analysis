"""Compute DSM morphology metrics and distance-to-water features."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import geopandas as gpd
import pandas as pd
import rasterio
from rasterio.merge import merge
from rasterio.transform import from_origin
from rasterstats import zonal_stats


DSM_THRESHOLD_M = 5.0


def resolve_dsm_paths() -> List[Path]:
    dsm_dir = Path(r"DSMs")
    if dsm_dir.exists():
        tif_candidates = sorted(dsm_dir.glob("*.tif")) + sorted(dsm_dir.glob("*.tiff"))
        if tif_candidates:
            return tif_candidates

    processed_dir = Path(r"data\processed")
    candidates = [
        path
        for path in list(processed_dir.rglob("*.tif")) + list(Path.cwd().rglob("*.tif"))
        if "dsm" in path.name.lower()
    ]
    return sorted(candidates)


def mosaic_dsm_tiles(dsm_paths: List[Path], output_path: Path) -> Optional[Path]:
    if output_path.exists():
        print("Using existing DSM mosaic.")
        return output_path

    print("Mosaicking DSM tiles in chunks (this may take a while)...")
    sources = [rasterio.open(path) for path in dsm_paths]
    try:
        first = sources[0]
        nodata = first.nodata
        resx, resy = first.res

        minx = min(src.bounds.left for src in sources)
        miny = min(src.bounds.bottom for src in sources)
        maxx = max(src.bounds.right for src in sources)
        maxy = max(src.bounds.top for src in sources)

        width = int(np.ceil((maxx - minx) / resx))
        height = int(np.ceil((maxy - miny) / abs(resy)))
        transform = from_origin(minx, maxy, resx, abs(resy))

        profile = first.profile
        profile.update(
            {
                "height": height,
                "width": width,
                "transform": transform,
                "driver": "GTiff",
                "count": first.count,
                "nodata": nodata,
                "BIGTIFF": "YES",
            }
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        tile_size = 1024
        with rasterio.open(output_path, "w", **profile) as dst:
            for row in range(0, height, tile_size):
                for col in range(0, width, tile_size):
                    window_height = min(tile_size, height - row)
                    window_width = min(tile_size, width - col)

                    left = minx + col * resx
                    right = left + window_width * resx
                    top = maxy - row * abs(resy)
                    bottom = top - window_height * abs(resy)

                    mosaic, _ = merge(
                        sources,
                        bounds=(left, bottom, right, top),
                        res=(resx, abs(resy)),
                        nodata=nodata,
                    )
                    dst.write(mosaic, window=((row, row + window_height), (col, col + window_width)))

        return output_path
    finally:
        for src in sources:
            src.close()


def load_grid(path: Path) -> gpd.GeoDataFrame:
    print("Loading grid with land cover...")
    gdf = gpd.read_file(path)
    if gdf.empty:
        raise ValueError("Grid layer is empty.")
    if gdf.crs is None:
        raise ValueError("Grid CRS is undefined.")
    return gdf


def load_urban_atlas(path: Path) -> gpd.GeoDataFrame:
    print("Loading Urban Atlas for water polygons...")
    gdf = gpd.read_file(path, columns=["class_2021", "geometry"])
    if gdf.empty:
        raise ValueError("Urban Atlas layer is empty.")
    if gdf.crs is None:
        raise ValueError("Urban Atlas CRS is undefined.")
    return gdf


def get_water_union(ua: gpd.GeoDataFrame) -> Optional[object]:
    water_classes = {"Water", "Wetlands"}
    water = ua[ua["class_2021"].isin(water_classes)].copy()
    if water.empty:
        print("Warning: no water polygons found in Urban Atlas.")
        return None

    if hasattr(water.geometry, "union_all"):
        return water.geometry.union_all()
    return water.geometry.unary_union


def high_object_share(masked_array) -> float:
    data = masked_array.compressed()
    if data.size == 0:
        return np.nan
    return float((data > DSM_THRESHOLD_M).sum() / data.size)


def compute_dsm_stats(
    grid: gpd.GeoDataFrame, dsm_path: Path
) -> pd.DataFrame:
    print("Computing DSM zonal stats...")
    with rasterio.open(dsm_path) as src:
        dsm_crs = src.crs
        nodata = src.nodata

    if dsm_crs is None:
        raise ValueError("DSM CRS is undefined.")

    if grid.crs != dsm_crs:
        grid_for_stats = grid.to_crs(dsm_crs)
    else:
        grid_for_stats = grid

    stats = zonal_stats(
        grid_for_stats,
        dsm_path,
        stats=["mean", "std"],
        add_stats={"high_object_share": high_object_share},
        nodata=nodata,
        geojson_out=False,
    )

    result = pd.DataFrame(stats)
    result = result.rename(
        columns={
            "mean": "dsm_mean_height",
            "std": "dsm_height_std",
        }
    )
    return result


def compute_svf_proxy(grid: gpd.GeoDataFrame) -> pd.Series:
    # SVF proxy increases with open space and decreases with height.
    # The formula dampens very high heights and avoids divide-by-zero with 0.001.
    open_space_share = grid[["green_share", "agriculture_share"]].sum(axis=1, min_count=1)
    return 1.0 - (grid["dsm_mean_height"] / (grid["dsm_mean_height"] + open_space_share + 0.001))


def main() -> int:
    grid_path = Path(r"data\processed\grid_with_landcover.gpkg")
    ua_path = Path(r"CLMS_UA_LCU_S2021_V025ha_DE033L1_AUGSBURG_03035_V01_R01_20250418.fgb")

    if not grid_path.exists():
        print("Error: grid_with_landcover.gpkg not found. Run step 4 first.")
        return 1

    if not ua_path.exists():
        candidates = list(Path.cwd().glob("*.fgb"))
        if len(candidates) == 1:
            ua_path = candidates[0]
            print("Default Urban Atlas file not found. Using the only .fgb in the project folder.")
        else:
            print("Error: Urban Atlas file not found.")
            return 1

    dsm_paths = resolve_dsm_paths()
    if not dsm_paths:
        print("Error: DSM raster not found. Please place it in DSMs or data/processed.")
        return 1

    if len(dsm_paths) == 1:
        dsm_path = dsm_paths[0]
    else:
        mosaic_path = Path(r"data\processed\dsm_mosaic.tif")
        dsm_path = mosaic_dsm_tiles(dsm_paths, mosaic_path)
        if dsm_path is None:
            print("Error: failed to build DSM mosaic.")
            return 1

    try:
        grid = load_grid(grid_path)
        ua = load_urban_atlas(ua_path)
    except Exception as exc:
        print(f"Error: {exc}")
        return 1

    try:
        dsm_stats = compute_dsm_stats(grid, dsm_path)
    except Exception as exc:
        print(f"Error: {exc}")
        return 1

    grid = grid.copy()
    grid["dsm_mean_height"] = dsm_stats["dsm_mean_height"].astype(float)
    grid["dsm_height_std"] = dsm_stats["dsm_height_std"].astype(float)
    grid["high_object_share"] = dsm_stats["high_object_share"].astype(float)

    grid["svf_proxy"] = compute_svf_proxy(grid)

    water_union = get_water_union(ua)
    if water_union is None:
        grid["dist_to_water"] = np.nan
    else:
        if grid.crs != ua.crs:
            ua = ua.to_crs(grid.crs)
            water_union = get_water_union(ua)
        grid["dist_to_water"] = grid.geometry.centroid.distance(water_union)

    output_gpkg = Path(r"data\processed\final_spatial_grid.gpkg")
    output_csv = Path(r"data\processed\final_analysis_dataset.csv")

    print("Saving outputs...")
    output_gpkg.parent.mkdir(parents=True, exist_ok=True)
    grid.to_file(output_gpkg, layer="final_spatial_grid", driver="GPKG")

    grid.drop(columns="geometry").to_csv(output_csv, index=False)

    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
