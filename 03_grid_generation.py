"""Generate a 100m analysis grid and attach raster summaries."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import numpy as np
import geopandas as gpd
from shapely.geometry import box
from rasterstats import zonal_stats


def load_boundary(path: Path) -> gpd.GeoDataFrame:
    print("Loading boundary layer...")
    gdf = gpd.read_file(path)
    if gdf.empty:
        raise ValueError("Boundary layer is empty.")
    if gdf.crs is None:
        raise ValueError("Boundary CRS is undefined.")
    if gdf.crs.to_epsg() != 3035:
        raise ValueError("Boundary CRS is not EPSG:3035.")
    return gdf


def build_grid(bounds: tuple[float, float, float, float], cell_size: float) -> gpd.GeoDataFrame:
    print("Building grid...")
    xmin, ymin, xmax, ymax = bounds

    x_coords = np.arange(xmin, xmax, cell_size)
    y_coords = np.arange(ymin, ymax, cell_size)

    polygons: List[box] = []
    for x in x_coords:
        for y in y_coords:
            polygons.append(box(x, y, x + cell_size, y + cell_size))

    grid = gpd.GeoDataFrame({"geometry": polygons}, crs="EPSG:3035")
    grid["grid_id"] = [f"G{idx + 1:07d}" for idx in range(len(grid))]
    return grid


def filter_to_boundary(grid: gpd.GeoDataFrame, boundary: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    print("Filtering grid to boundary extent...")
    boundary_union = boundary.geometry.unary_union
    filtered = grid[grid.intersects(boundary_union)].copy()
    filtered.reset_index(drop=True, inplace=True)
    return filtered


def save_grid(path: Path, grid: gpd.GeoDataFrame, layer: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    grid.to_file(path, layer=layer, driver="GPKG")


def add_raster_stats(
    grid: gpd.GeoDataFrame, lst_path: Path, ndvi_path: Path
) -> gpd.GeoDataFrame:
    print("Computing zonal stats for LST...")
    lst_stats = zonal_stats(
        grid,
        lst_path,
        stats=["mean", "max"],
        nodata=np.nan,
        geojson_out=False,
    )

    print("Computing zonal stats for NDVI...")
    ndvi_stats = zonal_stats(
        grid,
        ndvi_path,
        stats=["mean"],
        nodata=np.nan,
        geojson_out=False,
    )

    grid = grid.copy()
    grid["lst_mean"] = [item.get("mean", np.nan) for item in lst_stats]
    grid["lst_max"] = [item.get("max", np.nan) for item in lst_stats]
    grid["ndvi_mean"] = [item.get("mean", np.nan) for item in ndvi_stats]

    return grid


def main() -> int:
    boundary_path = Path(r"data\processed\augsburg_boundary.gpkg")
    lst_path = Path(r"data\processed\lst_celsius_cleaned.tif")
    ndvi_path = Path(r"data\processed\ndvi_cleaned.tif")

    if not boundary_path.exists():
        print("Error: boundary file not found.")
        return 1
    if not lst_path.exists() or not ndvi_path.exists():
        print("Error: raster outputs not found. Run step 2 first.")
        return 1

    try:
        boundary = load_boundary(boundary_path)
    except Exception as exc:
        print(f"Error: {exc}")
        return 1

    bounds = boundary.total_bounds
    print(f"Boundary bounds: {bounds}")

    grid = build_grid(bounds, cell_size=100.0)
    grid = filter_to_boundary(grid, boundary)
    print(f"Grid cells after filter: {len(grid)}")

    base_grid_path = Path(r"data\processed\analysis_grid_base.gpkg")
    print("Saving base grid...")
    save_grid(base_grid_path, grid, layer="analysis_grid_base")

    grid = add_raster_stats(grid, lst_path, ndvi_path)

    output_path = Path(r"data\processed\grid_with_rasters.gpkg")
    print("Saving grid with raster stats...")
    save_grid(output_path, grid, layer="grid_with_rasters")

    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
