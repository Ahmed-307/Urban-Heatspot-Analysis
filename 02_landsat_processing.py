"""Landsat 8/9 Level-2 processing for LST and NDVI."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling


def find_scene_files(landsat_dir: Path) -> Optional[Dict[str, Path]]:
    patterns = {
        "b10": "*_ST_B10.TIF",
        "b4": "*_SR_B4.TIF",
        "b5": "*_SR_B5.TIF",
        "qa": "*_QA_PIXEL.TIF",
    }

    candidates = {key: list(landsat_dir.glob(pattern)) for key, pattern in patterns.items()}
    if any(len(files) == 0 for files in candidates.values()):
        print("Error: missing one or more required band files in the landsat folder.")
        for key, files in candidates.items():
            print(f" - {key}: {len(files)} files")
        return None

    scene_ids = None
    for key, files in candidates.items():
        ids = {path.name.replace(patterns[key].replace("*", ""), "") for path in files}
        scene_ids = ids if scene_ids is None else scene_ids.intersection(ids)

    if not scene_ids:
        print("Error: could not match a common scene across required bands.")
        return None

    scene_id = sorted(scene_ids)[0]
    print(f"Using scene: {scene_id}")

    def match_file(files: list[Path], suffix: str) -> Optional[Path]:
        for path in files:
            if path.name.startswith(scene_id) and path.name.endswith(suffix):
                return path
        return None

    result = {
        "b10": match_file(candidates["b10"], "_ST_B10.TIF"),
        "b4": match_file(candidates["b4"], "_SR_B4.TIF"),
        "b5": match_file(candidates["b5"], "_SR_B5.TIF"),
        "qa": match_file(candidates["qa"], "_QA_PIXEL.TIF"),
    }

    if any(value is None for value in result.values()):
        print("Error: failed to resolve a complete set of band files for the scene.")
        return None

    return result


def build_clear_mask(qa: np.ndarray) -> np.ndarray:
    # Landsat Collection 2 QA_PIXEL bits (0-based):
    # 0 fill, 1 dilated cloud, 2 cirrus, 3 cloud, 4 cloud shadow, 5 snow, 7 water
    bitmask = (
        (1 << 0)
        | (1 << 1)
        | (1 << 2)
        | (1 << 3)
        | (1 << 4)
        | (1 << 5)
        | (1 << 7)
    )
    return (qa & bitmask) == 0


def compute_lst_celsius(b10: np.ndarray, clear_mask: np.ndarray) -> np.ndarray:
    lst_k = (b10 * 0.00341802) + 149.0
    lst_c = lst_k - 273.15
    lst_c = np.where(clear_mask, lst_c, np.nan).astype(np.float32)
    return lst_c


def compute_ndvi(b4: np.ndarray, b5: np.ndarray, clear_mask: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = (b5 - b4) / (b5 + b4)
    ndvi = np.clip(ndvi, -1.0, 1.0)
    ndvi = np.where(clear_mask, ndvi, np.nan).astype(np.float32)
    return ndvi


def reproject_to_epsg_3035(
    array: np.ndarray, src_profile: dict
) -> Tuple[np.ndarray, dict]:
    dst_crs = "EPSG:3035"
    transform, width, height = calculate_default_transform(
        src_profile["crs"],
        dst_crs,
        src_profile["width"],
        src_profile["height"],
        *src_profile["bounds"],
    )

    dst_array = np.full((height, width), np.nan, dtype=np.float32)
    reproject(
        source=array,
        destination=dst_array,
        src_transform=src_profile["transform"],
        src_crs=src_profile["crs"],
        dst_transform=transform,
        dst_crs=dst_crs,
        resampling=Resampling.bilinear,
        dst_nodata=np.nan,
        src_nodata=np.nan,
    )

    dst_profile = src_profile.copy()
    dst_profile.update(
        {
            "crs": dst_crs,
            "transform": transform,
            "width": width,
            "height": height,
            "dtype": "float32",
            "count": 1,
            "nodata": np.nan,
            "driver": "GTiff",
        }
    )
    return dst_array, dst_profile


def save_raster(path: Path, array: np.ndarray, profile: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array, 1)


def main() -> int:
    landsat_dir = Path(r"landsat")
    if not landsat_dir.exists():
        print("Error: landsat directory not found.")
        return 1

    scene_files = find_scene_files(landsat_dir)
    if scene_files is None:
        return 1

    print("Reading QA_PIXEL and bands...")
    with rasterio.open(scene_files["qa"]) as qa_src:
        qa = qa_src.read(1)
        profile = qa_src.profile
        bounds = qa_src.bounds

    with rasterio.open(scene_files["b10"]) as b10_src:
        b10 = b10_src.read(1).astype(np.float32)

    with rasterio.open(scene_files["b4"]) as b4_src:
        b4 = b4_src.read(1).astype(np.float32)

    with rasterio.open(scene_files["b5"]) as b5_src:
        b5 = b5_src.read(1).astype(np.float32)

    clear_mask = build_clear_mask(qa)

    lst_c = compute_lst_celsius(b10, clear_mask)
    ndvi = compute_ndvi(b4, b5, clear_mask)

    src_profile = {
        "crs": profile["crs"],
        "transform": profile["transform"],
        "width": profile["width"],
        "height": profile["height"],
        "bounds": bounds,
    }

    print("Reprojecting LST to EPSG:3035...")
    lst_proj, lst_profile = reproject_to_epsg_3035(lst_c, src_profile)

    print("Reprojecting NDVI to EPSG:3035...")
    ndvi_proj, ndvi_profile = reproject_to_epsg_3035(ndvi, src_profile)

    lst_out = Path(r"data\processed\lst_celsius_cleaned.tif")
    ndvi_out = Path(r"data\processed\ndvi_cleaned.tif")

    print("Saving outputs...")
    save_raster(lst_out, lst_proj, lst_profile)
    save_raster(ndvi_out, ndvi_proj, ndvi_profile)

    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
