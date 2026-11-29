import asyncio
import sys
from pathlib import Path

import laspy
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from tools.Preprocessing.convert import convert_point_cloud_format
from tools.Preprocessing.downsample import voxel_downsample
from tools.Preprocessing.filter import radius_filter, statistical_filter
from tools.Preprocessing.ground import extract_ground_points
from tools.Preprocessing.normalization import normalize_point_cloud


def _write_test_las(path: Path, xyz: np.ndarray) -> Path:
    hdr = laspy.LasHeader(point_format=3, version="1.2")
    hdr.scales = np.array([0.001, 0.001, 0.001])
    hdr.offsets = np.min(xyz, axis=0)
    las = laspy.LasData(hdr)
    las.x = xyz[:, 0]
    las.y = xyz[:, 1]
    las.z = xyz[:, 2]
    las.write(str(path))
    return path


def _make_sloped_forest_cloud() -> np.ndarray:
    rng = np.random.default_rng(42)
    # 20x20 m sloped ground plane: z_ground = 100 + 0.1 * x + 0.05 * y
    gx, gy = np.meshgrid(np.linspace(0.0, 20.0, 41), np.linspace(0.0, 20.0, 41))
    gx = gx.ravel()
    gy = gy.ravel()
    gz = 100.0 + 0.1 * gx + 0.05 * gy + rng.normal(0.0, 0.02, size=gx.size)
    ground = np.column_stack((gx, gy, gz))

    # Canopy points 8-12 m above ground
    cx = rng.uniform(4.0, 16.0, size=300)
    cy = rng.uniform(4.0, 16.0, size=300)
    cz = 100.0 + 0.1 * cx + 0.05 * cy + rng.uniform(8.0, 12.0, size=300)
    canopy = np.column_stack((cx, cy, cz))

    return np.vstack((ground, canopy))


def test_statistical_and_radius_filter_remove_far_outliers(tmp_path: Path):
    rng = np.random.default_rng(7)
    cluster = rng.normal(loc=[10.0, 10.0, 5.0], scale=0.15, size=(200, 3))
    outliers = np.array([[50.0, 50.0, 50.0], [-30.0, -30.0, 80.0], [10.0, 10.0, 90.0]])
    src = _write_test_las(tmp_path / "noisy.las", np.vstack((cluster, outliers)))

    stat_res = asyncio.run(statistical_filter(str(src), output_path=str(tmp_path / "stat"), nb_neighbors=10, std_ratio=2.0))
    assert stat_res["status"] == "success"
    assert stat_res["data"]["removed_points"] >= 3
    assert Path(stat_res["output_path"]).is_file()

    rad_res = asyncio.run(radius_filter(str(src), output_path=str(tmp_path / "rad"), nb_points=5, radius=0.5))
    assert rad_res["status"] == "success"
    assert rad_res["data"]["removed_points"] >= 3
    assert Path(rad_res["output_path"]).is_file()


def test_voxel_downsample_reduces_dense_cloud(tmp_path: Path):
    gx, gy, gz = np.meshgrid(np.linspace(0, 2, 11), np.linspace(0, 2, 11), np.linspace(0, 2, 5))
    xyz = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
    src = _write_test_las(tmp_path / "dense.las", xyz)

    res = asyncio.run(voxel_downsample(str(src), output_path=str(tmp_path / "down"), voxel_size=0.5))
    assert res["status"] == "success"
    assert 0 < res["data"]["downsampled_points"] < res["data"]["original_points"]
    assert Path(res["output_path"]).is_file()


def test_convert_point_cloud_format_las_to_ply_txt_xyz(tmp_path: Path):
    xyz = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], dtype=np.float64)
    src = _write_test_las(tmp_path / "sample.las", xyz)

    for fmt in ("ply", "txt", "xyz", "laz"):
        res = asyncio.run(convert_point_cloud_format(str(src), target_format=fmt, output_path=str(tmp_path / f"out_{fmt}")))
        assert res["status"] == "success"
        out_file = Path(res["output_path"])
        assert out_file.is_file()
        if fmt == "ply":
            text = out_file.read_text(encoding="ascii")
            assert text.startswith("ply\nformat ascii 1.0\nelement vertex 3\n")


def test_extract_ground_points_and_normalize_on_sloped_forest(tmp_path: Path):
    xyz = _make_sloped_forest_cloud()
    src = _write_test_las(tmp_path / "slope.las", xyz)

    g_res = asyncio.run(extract_ground_points(str(src), output_path=str(tmp_path / "ground"), cloth_resolution=1.0, class_threshold=0.35))
    assert g_res["status"] == "success"
    assert g_res["data"]["ground_points"] > 1000
    assert g_res["data"]["non_ground_points"] >= 250
    assert Path(g_res["data"]["ground_file"]).is_file()
    assert Path(g_res["data"]["non_ground_file"]).is_file()

    n_res = asyncio.run(normalize_point_cloud(str(src), output_path=str(tmp_path / "norm"), cloth_resolution=1.0))
    assert n_res["status"] == "success"
    norm_las = laspy.read(n_res["output_path"])
    # Normalized ground points should sit near 0 m and canopy tops near 12 m (NOT 100-115 m)
    assert -0.6 <= float(np.min(norm_las.z)) <= 0.6
    assert 11.0 <= float(np.max(norm_las.z)) <= 13.0
