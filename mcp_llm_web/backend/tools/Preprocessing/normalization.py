import os
import sys
from pathlib import Path

current_file_path = os.path.abspath(__file__)
current_dir = os.path.dirname(current_file_path)
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(project_root)

import numpy as np
import laspy
from mcp.server.fastmcp import FastMCP
from tools.Preprocessing.read import read_point_cloud
from tools.Preprocessing.write import dataframe_to_las
from tools.Preprocessing.utils import clean_point_cloud, get_xyz_array
from tools.Preprocessing.ground import filter_ground_indices
from tools.Segmentation.point_instances import (
    HEIGHT_DIMENSION, compute_height_above_ground, interpolate_ground_elevation,
)

try:
    import ground_raster
except ImportError:
    ground_raster = None

mcp = FastMCP("PointCloudNormalizer")


def _normalize_heights_idw(xyz: np.ndarray, ground: np.ndarray) -> np.ndarray:
    normalized = xyz.astype(np.float64, copy=True)
    if len(ground):
        elevation = interpolate_ground_elevation(
            normalized[:, :2], ground[:, :2].astype(np.float64), ground[:, 2].astype(np.float64),
            distance_floor=1e-6, exact_distance=1e-9, workers=-1,
        )
    else:
        elevation = float(np.min(normalized[:, 2]))
    normalized[:, 2] -= elevation
    return normalized


def _write_height_dimension(file_path: str, output_path: str) -> dict:
    source = Path(file_path)
    if source.suffix.lower() not in (".las", ".laz"):
        raise ValueError("保留原始 Z 需要 LAS 或 LAZ。")
    cloud = laspy.read(source)
    hag, method = compute_height_above_ground(cloud)
    finite = hag[np.isfinite(hag)]
    if not len(finite):
        raise ValueError("点云没有有效的离地高度。")
    dimensions = {name.lower(): name for name in cloud.point_format.dimension_names}
    field = dimensions.get(HEIGHT_DIMENSION)
    if field is None:
        cloud.add_extra_dim(laspy.ExtraBytesParams(name=HEIGHT_DIMENSION, type=np.float64))
        cloud[HEIGHT_DIMENSION] = hag
    elif np.asarray(cloud[field]).dtype != np.dtype("float64"):
        raise ValueError("已有 lidaragent_hag 字段须为 float64 类型的米制离地高度。")
    elif method != "existing_field":
        cloud[field] = hag

    folder = Path(output_path)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{source.stem}_hag.las"
    cloud.write(target)
    return {
        "status": "success",
        "output_path": str(target),
        "message": "已保留原始坐标并写出米制离地高度。",
        "data": {
            "height_field": field or HEIGHT_DIMENSION,
            "hag_method": method,
            "height_min": round(float(finite.min()), 2),
            "height_max": round(float(finite.max()), 2),
        },
    }


@mcp.tool(
    name="normalize_point_cloud",
    description=(
        "Normalize point cloud heights relative to ground surface. "
        "Uses CSF to detect ground points for legacy Z normalization. "
        "Set preserve_z=true for LAS/LAZ to retain source Z and write or reuse lidaragent_hag. "
        "If the user does not provide the file_path, ask them to clarify it. "
        "If the user does not specify an output path, results will be saved in the current directory."
    ),
)
async def normalize_point_cloud(
    file_path: str, output_path: str = "./", cloth_resolution: float = 0.1, preserve_z: bool = False
) -> dict:
    """
    Normalize point cloud heights relative to ground surface.

    Args:
        file_path (str): Path to input point cloud file (.las/.laz/.ply)
        output_path (str): Directory to save normalized point cloud
        cloth_resolution (float): CSF cloth resolution for ground filtering

    Returns:
        dict: {
            "status": "success" | "error",
            "output_path": str | None,
            "message": str,
            "data": dict | None
        }
    """
    if preserve_z:
        try:
            return _write_height_dimension(file_path, output_path)
        except (ValueError, OSError, laspy.errors.LaspyException) as exc:
            return {"status": "error", "output_path": None, "message": str(exc), "data": None}

    try:
        df = read_point_cloud(file_path)
    except Exception as e:
        return {
            "status": "error",
            "output_path": None,
            "message": f"读取点云文件失败: {e}",
            "data": None,
        }

    df_clean = clean_point_cloud(df)

    if "z" not in df_clean.columns:
        return {
            "status": "error",
            "output_path": None,
            "message": "点云缺少 'z' 坐标",
            "data": None,
        }

    xyz = get_xyz_array(df_clean)

    ground_index, non_ground_index = filter_ground_indices(xyz, cloth_resolution)

    ground = xyz[ground_index]
    nonground = xyz[non_ground_index]

    if ground_raster is not None:
        normalized = ground_raster.correct_point_cloud(xyz, ground)
    else:
        normalized = _normalize_heights_idw(xyz, ground)

    df_normalized = df_clean.copy()
    df_normalized["z"] = normalized[:, 2]

    os.makedirs(output_path, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(file_path))[0]
    output_file = os.path.join(output_path, f"{base_name}_normalized.las")

    dataframe_to_las(df_normalized, output_file)

    height_min = round(df_normalized["z"].min(), 2)
    height_max = round(df_normalized["z"].max(), 2)

    return {
        "status": "success",
        "output_path": output_file,
        "message": f"成功归一化点云。地面点: {len(ground)}, 非地面点: {len(nonground)}。高度范围: {height_min} 到 {height_max} m。",
        "data": {
            "ground_points": len(ground),
            "non_ground_points": len(nonground),
            "height_min": height_min,
            "height_max": height_max,
        },
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
