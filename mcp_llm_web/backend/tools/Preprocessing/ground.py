import os
import sys
import json
import subprocess

current_file_path = os.path.abspath(__file__)
current_dir = os.path.dirname(current_file_path)
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.append(project_root)

import importlib.util
import numpy as np
import pandas as pd
import laspy
from scipy.ndimage import distance_transform_edt, gaussian_filter, grey_opening
from mcp.server.fastmcp import FastMCP
from tools.Preprocessing.read import read_point_cloud
from tools.Preprocessing.write import dataframe_to_las
from tools.Preprocessing.utils import clean_point_cloud

_HAS_CSF = importlib.util.find_spec("CSF") is not None

mcp = FastMCP("GroundFilter")

_CSF_SCRIPT = '''
import sys
import os
import numpy as np
import json

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import CSF

def run_csf(xyz_data, cloth_resolution, class_threshold):
    csf = CSF.CSF()
    csf.params.bSloopSmooth = False
    csf.params.cloth_resolution = cloth_resolution
    csf.params.iter_time = 500
    csf.params.class_threshold = class_threshold
    csf.params.rigidness = 3
    
    csf.setPointCloud(xyz_data)
    ground_index = CSF.VecInt()
    non_ground_index = CSF.VecInt()
    csf.do_filtering(ground_index, non_ground_index)
    
    return np.array(ground_index).tolist(), np.array(non_ground_index).tolist()

if __name__ == "__main__":
    data = json.load(sys.stdin)
    ground_idx, non_ground_idx = run_csf(
        np.array(data["xyz"]), data["cloth_resolution"], data["class_threshold"]
    )
    result = {"ground": ground_idx, "non_ground": non_ground_idx}
    json.dump(result, sys.stderr)
'''


def _fallback_ground_filter(
    xyz: np.ndarray, cloth_resolution: float = 0.1, class_threshold: float = 0.3
) -> tuple[np.ndarray, np.ndarray]:
    """Cross-platform NumPy/SciPy morphological ground filter fallback when CSF is unavailable."""
    n = len(xyz)
    if n == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty

    x = xyz[:, 0].astype(np.float64)
    y = xyz[:, 1].astype(np.float64)
    z = xyz[:, 2].astype(np.float64)

    cell = max(float(cloth_resolution), 1.0)
    x_min, y_min = float(np.min(x)), float(np.min(y))
    cols = np.floor((x - x_min) / cell).astype(np.int64)
    rows = np.floor((y - y_min) / cell).astype(np.int64)
    ncols = int(np.max(cols)) + 1
    nrows = int(np.max(rows)) + 1

    # Cap grid size to protect memory on huge sparse extents
    max_dim = 2048
    if nrows > max_dim or ncols > max_dim:
        span = max(float(np.max(x) - x_min), float(np.max(y) - y_min), 1.0)
        cell = max(cell, span / max_dim)
        cols = np.floor((x - x_min) / cell).astype(np.int64)
        rows = np.floor((y - y_min) / cell).astype(np.int64)
        ncols = int(np.max(cols)) + 1
        nrows = int(np.max(rows)) + 1

    grid = np.full((nrows, ncols), np.inf, dtype=np.float64)
    np.minimum.at(grid, (rows, cols), z)
    empty_mask = ~np.isfinite(grid)
    if np.any(empty_mask):
        _, nearest_idx = distance_transform_edt(empty_mask, return_indices=True)
        grid = grid[nearest_idx[0], nearest_idx[1]]

    if nrows >= 3 and ncols >= 3:
        ground_surface = grey_opening(grid, size=(3, 3))
        ground_surface = gaussian_filter(ground_surface, sigma=1.0, mode="nearest")
    else:
        ground_surface = grid

    point_ground_z = ground_surface[rows, cols]
    thresh = max(float(class_threshold), 0.05)
    is_ground = (z - point_ground_z) <= thresh

    if not np.any(is_ground):
        cutoff = float(np.percentile(z, 5.0))
        is_ground = z <= cutoff

    ground_idx = np.flatnonzero(is_ground).astype(np.int64)
    non_ground_idx = np.flatnonzero(~is_ground).astype(np.int64)
    return ground_idx, non_ground_idx


def filter_ground_indices(
    xyz: np.ndarray, cloth_resolution: float = 0.1, class_threshold: float = 0.3,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ground/non-ground row indices using CSF or the SciPy fallback."""
    if _HAS_CSF:
        input_data = {
            "xyz": xyz.tolist(),
            "cloth_resolution": cloth_resolution,
            "class_threshold": class_threshold,
        }
        try:
            proc = subprocess.Popen(
                [sys.executable, "-c", _CSF_SCRIPT],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            _, stderr = proc.communicate(json.dumps(input_data))
            if proc.returncode == 0:
                result = json.loads(stderr)
                return np.asarray(result["ground"], dtype=np.int64), np.asarray(result["non_ground"], dtype=np.int64)
        except (OSError, ValueError, KeyError, TypeError):
            pass
    return _fallback_ground_filter(xyz, cloth_resolution, class_threshold)


@mcp.tool(
    name="extract_ground_points",
    description=(
        "Extract ground and non-ground points from point cloud using CSF (Cloth Simulation Filter) algorithm. "
        "Separates ground from vegetation, buildings, and other objects. "
        "If user does not provide file_path, ask them to clarify it. "
        "If user does not specify an output path, results will be saved in current directory."
    ),
)
async def extract_ground_points(
    file_path: str,
    output_path: str = "./",
    cloth_resolution: float = 0.1,
    class_threshold: float = 0.3,
) -> dict:
    """
    Extract ground and non-ground points from point cloud using CSF algorithm.

    Args:
        file_path (str): Path to input point cloud file
        output_path (str): Directory to save filtered point clouds
        cloth_resolution (float): Cloth resolution for CSF algorithm (default: 0.1)
        class_threshold (float): Classification threshold (default: 0.3)

    Returns:
        dict: {
            "status": "success" | "error",
            "output_path": str | None,
            "message": str,
            "data": dict | None
        }
    """
    try:
        df = read_point_cloud(file_path)
        df = clean_point_cloud(df)
    except Exception as e:
        return {
            "status": "error",
            "output_path": None,
            "message": f"读取点云文件失败: {e}",
            "data": None,
        }

    if "z" not in df.columns:
        return {
            "status": "error",
            "output_path": None,
            "message": "点云缺少 'z' 坐标",
            "data": None,
        }

    xyz = df[["x", "y", "z"]].values

    ground_index, non_ground_index = filter_ground_indices(xyz, cloth_resolution, class_threshold)

    ground_points = xyz[ground_index]
    non_ground_points = xyz[non_ground_index]

    os.makedirs(output_path, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(file_path))[0]

    ground_df = df.iloc[ground_index].copy()
    non_ground_df = df.iloc[non_ground_index].copy()

    ground_df["classification"] = 2
    non_ground_df["classification"] = 1

    ground_output = os.path.join(output_path, f"{base_name}_ground.las")
    non_ground_output = os.path.join(output_path, f"{base_name}_nonground.las")

    dataframe_to_las(ground_df, ground_output)
    dataframe_to_las(non_ground_df, non_ground_output)

    ground_ratio = len(ground_points) / len(xyz) * 100

    return {
        "status": "success",
        "output_path": ground_output,
        "message": f"成功分离地面点与非地面点。地面点: {len(ground_points)}，非地面点: {len(non_ground_points)}，地面占比: {ground_ratio:.1f}%",
        "data": {
            "ground_points": len(ground_points),
            "non_ground_points": len(non_ground_points),
            "ground_ratio": round(ground_ratio, 2),
            "ground_file": ground_output,
            "non_ground_file": non_ground_output,
        },
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
