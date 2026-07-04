"""Environment setup and boundary extraction for Augsburg Urban Atlas data."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional


def validate_spatial_stack() -> bool:
    print("Validating spatial Python stack...")
    try:
        import geopandas as gpd
        import rasterio
        import shapely
        import pyproj
    except Exception as exc:
        print(f"Error: failed to import core spatial packages: {exc}")
        return False

    try:
        _ = gpd.GeoSeries.from_wkt(["POINT (0 0)"], crs="EPSG:4326").to_crs("EPSG:3857")
        _ = shapely.geometry.Point(0, 0).buffer(1)
        _ = pyproj.CRS.from_epsg(4326)
        with rasterio.Env():
            pass
    except Exception as exc:
        print(f"Error: spatial stack validation failed: {exc}")
        return False

    print("Spatial stack OK.")
    return True


def resolve_fgb_path(default_path: Path) -> Optional[Path]:
    if default_path.exists():
        return default_path

    candidates = list(Path.cwd().glob("*.fgb"))
    if len(candidates) == 1:
        print("Default .fgb not found. Using the only .fgb in the project folder.")
        return candidates[0]

    if len(candidates) > 1:
        print("Error: multiple .fgb files found. Please specify the correct file path.")
        for item in candidates:
            print(f" - {item}")
        return None

    print("Error: no .fgb files found in the project folder.")
    return None


def read_urban_atlas(fgb_path: Path):
    print("Reading FlatGeobuf dataset...")
    try:
        import geopandas as gpd

        gdf = gpd.read_file(fgb_path)
        print(f"Read {len(gdf)} features.")
        return gdf
    except Exception as exc:
        print(f"Error: failed to read .fgb file: {exc}")
        return None


def ensure_crs_3035(gdf):
    target_epsg = 3035
    current_crs = gdf.crs

    if current_crs is None:
        print("Warning: input CRS is undefined. Reprojection skipped.")
        return gdf

    print(f"Current CRS: {current_crs}")

    try:
        epsg_code = current_crs.to_epsg()
    except Exception:
        epsg_code = None

    if epsg_code == target_epsg:
        print("CRS is already EPSG:3035.")
        return gdf

    print("Reprojecting to EPSG:3035...")
    try:
        return gdf.to_crs(epsg=target_epsg)
    except Exception as exc:
        print(f"Error: failed to reproject dataset: {exc}")
        return gdf


def create_project_layout(root: Path) -> None:
    print("Ensuring project directory layout...")
    folders = [
        root / "data" / "raw",
        root / "data" / "processed",
        root / "notebooks",
        root / "output" / "plots",
        root / "output" / "maps",
    ]
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
    print("Project directories ready.")


def dissolve_boundary(gdf, output_path: Path) -> bool:
    print("Creating unified boundary...")
    try:
        dissolved = gdf.dissolve()
        boundary_gdf = dissolved.reset_index(drop=True)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        boundary_gdf.to_file(output_path, layer="augsburg_boundary", driver="GPKG")
        print(f"Boundary saved to {output_path}")
        return True
    except Exception as exc:
        print(f"Error: failed to create boundary layer: {exc}")
        return False


def main() -> int:
    if not validate_spatial_stack():
        return 1

    project_root = Path.cwd()
    create_project_layout(project_root)

    default_fgb = project_root / "CLMS_UA_LCU_S2021_V025ha_DE033L1_AUGSBURG.fgb"
    fgb_path = resolve_fgb_path(default_fgb)
    if fgb_path is None:
        return 1

    gdf = read_urban_atlas(fgb_path)
    if gdf is None or gdf.empty:
        print("Error: dataset is empty or unreadable.")
        return 1

    gdf = ensure_crs_3035(gdf)

    output_gpkg = project_root / "data" / "processed" / "augsburg_boundary.gpkg"
    if not dissolve_boundary(gdf, output_gpkg):
        return 1

    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
