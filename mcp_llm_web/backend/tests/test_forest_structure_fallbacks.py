import asyncio
import importlib.util
import math
import sys
from pathlib import Path

import laspy
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def _load_tool(filename: str, mod_name: str):
    path = BACKEND_DIR / "tools" / "ForestParams" / filename
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _make_segmented_canopy_las(path: Path) -> Path:
    rng = np.random.default_rng(123)
    # 10x10 m plot with ground (tid=0) and 2 canopies (tid=1, 2) at varying heights
    gx, gy = np.meshgrid(np.linspace(0.0, 10.0, 21), np.linspace(0.0, 10.0, 21))
    g_xyz = np.column_stack((gx.ravel(), gy.ravel(), np.zeros(gx.size)))
    g_tid = np.zeros(gx.size, dtype=np.int32)

    # Tree 1: dense dome centered at (3, 3), height 4-12 m
    cx1, cy1 = np.meshgrid(np.linspace(1.0, 5.0, 25), np.linspace(1.0, 5.0, 25))
    cx1, cy1 = cx1.ravel(), cy1.ravel()
    r1 = np.hypot(cx1 - 3.0, cy1 - 3.0)
    z1 = np.maximum(3.0, 12.0 - 1.5 * r1) + rng.normal(0.0, 0.4, size=cx1.size)
    # Add multi-layer foliage points inside crown 1
    z1_low = np.maximum(2.0, z1 - rng.uniform(1.0, 4.0, size=cx1.size))
    t1_xyz = np.vstack((np.column_stack((cx1, cy1, z1)), np.column_stack((cx1, cy1, z1_low))))
    t1_tid = np.ones(len(t1_xyz), dtype=np.int32)

    # Tree 2: taller dome centered at (7.5, 7.5), height 6-18 m
    cx2, cy2 = np.meshgrid(np.linspace(5.5, 9.5, 25), np.linspace(5.5, 9.5, 25))
    cx2, cy2 = cx2.ravel(), cy2.ravel()
    r2 = np.hypot(cx2 - 7.5, cy2 - 7.5)
    z2 = np.maximum(5.0, 18.0 - 2.0 * r2) + rng.normal(0.0, 0.5, size=cx2.size)
    z2_low = np.maximum(3.0, z2 - rng.uniform(1.5, 5.0, size=cx2.size))
    t2_xyz = np.vstack((np.column_stack((cx2, cy2, z2)), np.column_stack((cx2, cy2, z2_low))))
    t2_tid = np.full(len(t2_xyz), 2, dtype=np.int32)

    xyz = np.vstack((g_xyz, t1_xyz, t2_xyz))
    tid = np.concatenate((g_tid, t1_tid, t2_tid))

    hdr = laspy.LasHeader(point_format=3, version="1.2")
    hdr.scales = np.array([0.001, 0.001, 0.001])
    hdr.offsets = np.min(xyz, axis=0)
    las = laspy.LasData(hdr)
    las.x = xyz[:, 0]
    las.y = xyz[:, 1]
    las.z = xyz[:, 2]
    las.add_extra_dim(laspy.ExtraBytesParams(name="lidaragent_tree_id", type="int32"))
    las["lidaragent_tree_id"] = tid
    las.write(str(path))
    return path


def test_forest_structure_tools_4_to_10_cross_platform(tmp_path: Path):
    src = _make_segmented_canopy_las(tmp_path / "canopy.las")

    # 4. GapFraction
    m4 = _load_tool("4.GapFraction.py", "gap_fraction_mod")
    r4 = asyncio.run(m4.extract_gap_fraction(str(src), output_path=str(tmp_path / "gap")))
    assert r4["status"] == "success"
    assert 0.0 <= r4["data"]["gap_fraction"] <= 1.0
    assert Path(r4["output_path"]).is_file()

    # 5. TopRugosity
    m5 = _load_tool("5.TopRugosity.py", "top_rugosity_mod")
    r5 = asyncio.run(m5.extract_top_rugosity(str(src), output_path=str(tmp_path / "rug"), voxel_size=0.5))
    assert r5["status"] == "success"
    assert r5["data"]["top_rugosity"] > 0.0
    assert Path(r5["output_path"]).is_file()

    # 6. RumpleIndex
    m6 = _load_tool("6.RumpleIndex.py", "rumple_index_mod")
    r6 = asyncio.run(m6.extract_rumple_index(str(src), output_path=str(tmp_path / "rumple"), voxel_size=0.5))
    assert r6["status"] == "success"
    assert r6["data"]["rumple_index"] >= 1.0
    assert Path(r6["output_path"]).is_file()

    # 7. GiniCoeff
    m7 = _load_tool("7.GiniCoeff.py", "gini_coeff_mod")
    r7 = asyncio.run(m7.extract_gini_coeff(str(src), output_path=str(tmp_path / "gini")))
    assert r7["status"] == "success"
    assert 0.0 <= r7["data"]["gini_coeff"] <= 1.0
    assert Path(r7["output_path"]).is_file()

    # 8. LAI
    m8 = _load_tool("8.LAI.py", "lai_mod")
    r8 = asyncio.run(m8.extract_lai(str(src), output_path=str(tmp_path / "lai"), voxel_size=0.2))
    assert r8["status"] == "success"
    assert r8["data"]["lai"] > 0.0
    assert Path(r8["output_path"]).is_file()

    # 9. FHD
    m9 = _load_tool("9.FHD.py", "fhd_mod")
    r9 = asyncio.run(m9.extract_fhd(str(src), output_path=str(tmp_path / "fhd"), voxel_size=0.2))
    assert r9["status"] == "success"
    assert math.isfinite(r9["data"]["fhd"]) and r9["data"]["fhd"] > 0.0
    assert Path(r9["output_path"]).is_file()

    # 10. Filling
    m10 = _load_tool("10.Filling.py", "filling_mod")
    out_fill = tmp_path / "fill"
    r10 = asyncio.run(m10.compute_3d_fill_index(str(src), output_path=str(out_fill), pillar_size=1.0, voxel_size=0.2))
    assert isinstance(r10, str) and "Successfully extracted 3D spatial filling index" in r10
    assert (out_fill / "Filling.tif").is_file()
    assert (out_fill / "Filling.csv").is_file()
