import asyncio

import laspy
import numpy as np
import pytest
import rasterio
from pyproj import CRS
from rasterio.transform import from_origin

from app.services.forest_agents import PreprocessingAgent
from app.services.mcp_service import WATERSHED_TOOL
from tools.Preprocessing import ground
from tools.Preprocessing.normalization import normalize_point_cloud
from tools.Product.chm import generate_chm
from tools.Product.dtm import generate_dtm
from tools.Segmentation.point_instances import compute_height_above_ground
from tools.Segmentation.watershed_segmentation import build_chm_and_normalized_cloud_from_las


@pytest.fixture
def small_plot(tmp_path):
    x, y = np.meshgrid(np.arange(5, dtype=float), np.arange(5, dtype=float))
    ground_xyz = np.column_stack((x.ravel(), y.ravel(), 100.0 + 0.1 * x.ravel()))
    xyz = np.vstack([ground_xyz, ground_xyz[[6, 7, 11, 12]] + [0, 0, 8]])
    header = laspy.LasHeader(point_format=2, version="1.2")
    header.scales = [0.001, 0.001, 0.001]
    header.add_crs(CRS.from_epsg(25833))
    las = laspy.LasData(header)
    las.xyz = xyz
    las.intensity = np.arange(len(xyz), dtype=np.uint16)
    las.add_extra_dim(laspy.ExtraBytesParams(name="treeID", type="i4"))
    las.treeID = np.r_[np.zeros(len(ground_xyz)), np.ones(4)].astype(np.int32)
    path = tmp_path / "small_plot.las"
    las.write(path)
    return path


@pytest.mark.parametrize("tool", [generate_chm, generate_dtm])
@pytest.mark.parametrize("csf_present", [False, True], ids=["missing_csf", "failed_csf_subprocess"])
def test_products_fall_back_for_unclassified_cloud(tmp_path, small_plot, monkeypatch, tool, csf_present):
    class FailedProcess:
        returncode = 1

        def communicate(self, data):
            return "", "CSF process failed"

    monkeypatch.setattr(ground, "_HAS_CSF", csf_present)
    monkeypatch.setattr(ground.subprocess, "Popen", lambda *args, **kwargs: FailedProcess())
    result = asyncio.run(tool(str(small_plot), output_path=str(tmp_path / "out"), resolution=1))
    assert result["status"] == "success", result
    with rasterio.open(result["output_path"]) as raster:
        assert raster.crs.to_epsg() == 25833
        values = raster.read(1, masked=True).compressed()
        assert len(values)
        if tool is generate_chm:
            assert 7.5 < values.max() < 8.5
        else:
            assert 99.5 < values.min() <= values.max() < 101.5


def test_normalization_preserves_source_records_and_shares_classified_hag(tmp_path, small_plot):
    original = laspy.read(small_plot)
    original.classification = np.r_[np.full(25, 2), np.full(4, 1)].astype(np.uint8)
    original.write(small_plot)
    expected, method = compute_height_above_ground(original)
    assert method == "ground_class_idw"

    result = asyncio.run(normalize_point_cloud(str(small_plot), str(tmp_path / "normalized"), preserve_z=True))
    assert result["status"] == "success", result
    normalized = laspy.read(result["output_path"])
    assert normalized.header.parse_crs() == original.header.parse_crs()
    assert np.array_equal(normalized.header.scales, original.header.scales)
    assert np.array_equal(normalized.header.offsets, original.header.offsets)
    for field in original.point_format.dimension_names:
        np.testing.assert_array_equal(normalized[field], original[field], err_msg=field)
    assert normalized.lidaragent_hag.dtype == np.dtype("float64")
    np.testing.assert_array_equal(normalized.lidaragent_hag, expected)
    reused, reference = compute_height_above_ground(normalized)
    assert reference == "existing_field"
    np.testing.assert_array_equal(reused, expected)


def test_registered_chm_cloud_branch_reuses_existing_hag(tmp_path, small_plot):
    original = laspy.read(small_plot)
    original.classification = np.r_[np.full(25, 2), np.full(4, 1)].astype(np.uint8)
    explicit_hag = np.r_[np.zeros(25), np.full(4, 5.0)]
    original.add_extra_dim(laspy.ExtraBytesParams(name="lidaragent_hag", type="f8"))
    original.lidaragent_hag = explicit_hag
    original.write(small_plot)

    canopy, valid, _, _, _, cloud = build_chm_and_normalized_cloud_from_las(
        small_plot, 1.0, include_chm=False
    )
    assert canopy is None and valid is None
    np.testing.assert_array_equal(cloud[:, :2], original.xyz[:, :2])
    np.testing.assert_array_equal(cloud[:, 2], explicit_hag)


@pytest.mark.parametrize("registered", [False, True])
def test_preprocessing_agent_passes_shared_input_provenance(small_plot, registered):
    cloud = laspy.read(small_plot)
    cloud.classification[0] = 2
    cloud.add_extra_dim(laspy.ExtraBytesParams(name="lidaragent_hag", type="f8"))
    cloud.lidaragent_hag = np.r_[np.zeros(25), np.full(4, 8.0)]
    cloud.write(small_plot)
    files = [{"file_path": str(small_plot), "filename": small_plot.name}]
    expected = {"hag_field": "lidaragent_hag", "ground_classification": 2}
    if registered:
        chm = small_plot.with_name("registered_chm.tif")
        with rasterio.open(
            chm, "w", driver="GTiff", width=5, height=5, count=1, dtype="float32",
            crs="EPSG:25833", transform=from_origin(0, 5, 1, 1),
        ) as raster:
            raster.write(np.ones((5, 5), dtype=np.float32), 1)
        files.append({"file_path": str(chm), "filename": chm.name})
        expected["chm"] = str(chm)

    prepared = PreprocessingAgent().prepare(files, WATERSHED_TOOL, [WATERSHED_TOOL])

    assert prepared.reused_inputs == expected
    assert prepared.reused_chm is registered
    assert prepared.files == files


def test_large_cloud_preprocessing_keeps_header_only_before_confirmation(small_plot, monkeypatch):
    cloud = laspy.read(small_plot)
    cloud.add_extra_dim(laspy.ExtraBytesParams(name="lidaragent_hag", type="f8"))
    cloud.write(small_plot)
    reader = laspy.open(small_plot)
    reader.header.point_count = 100_000_001

    def read_points(*_):
        pytest.fail("Large preprocessing preflight must not read the LAS payload.")

    monkeypatch.setattr(reader, "read_points", read_points)
    monkeypatch.setattr(laspy, "open", lambda *_: reader)
    files = [{"file_path": str(small_plot), "filename": small_plot.name}]

    prepared = PreprocessingAgent().prepare(files, WATERSHED_TOOL, [WATERSHED_TOOL])

    assert prepared.height_field == "lidaragent_hag"
    assert prepared.reused_inputs == {"sampled_points": 0}


def test_mcp_service_forwards_normalize_preserve_z_and_validates(small_plot):
    from app.services.mcp_service import MCPService

    svc = MCPService()
    file_context = [{"file_path": str(small_plot), "filename": small_plot.name}]
    args = svc.parse_normalize_args(
        "保留原始 Z 计算离地高度", {}, file_context, {"preserve_z": True, "cloth_resolution": 0.25}
    )
    assert args["file_path"] == str(small_plot)
    assert args["preserve_z"] is True
    assert args["cloth_resolution"] == 0.25

    with pytest.raises(ValueError, match="preserve_z"):
        svc.parse_normalize_args("归一化", {}, file_context, {"preserve_z": "yes"})
    with pytest.raises(ValueError, match="cloth_resolution"):
        svc.parse_normalize_args("归一化", {}, file_context, {"cloth_resolution": 0})


def test_web_router_preserves_normalize_preserve_z_argument(small_plot, monkeypatch):
    import json
    from app.services.agent_service import agent_service
    from app.services.llm_service import llm_service
    from app.services.mcp_service import NORMALIZE_TOOL, mcp_service

    monkeypatch.setattr(mcp_service, "all_tools", {NORMALIZE_TOOL: {"description": "", "inputSchema": {}}})

    async def fake_chat_complete(messages):
        return {
            "content": json.dumps({
                "tool_name": NORMALIZE_TOOL,
                "reason": "keep Z and compute lidaragent_hag",
                "arguments": {"preserve_z": True, "cloth_resolution": 0.2},
            }),
            "reasoning": "",
            "role": "assistant",
        }

    called = {}

    async def fake_call_tool(tool_name, query, file_context, arguments=None, **kwargs):
        called["tool_name"] = tool_name
        called["arguments"] = arguments
        return {"status": "success", "output_path": str(small_plot), "message": "ok", "data": {}}

    monkeypatch.setattr(llm_service, "chat_complete", fake_chat_complete)
    monkeypatch.setattr(mcp_service, "call_tool", fake_call_tool)
    files = [{"id": "f1", "file_path": str(small_plot), "filename": small_plot.name}]

    asyncio.run(agent_service.process_message("保留原始Z，只计算离地高度", [], files))
    assert called == {"tool_name": NORMALIZE_TOOL, "arguments": {"preserve_z": True, "cloth_resolution": 0.2}}


def test_chm_and_lewos_scripts_import_standalone_without_pythonpath():
    import os
    import subprocess
    import sys
    from pathlib import Path

    backend = Path(__file__).resolve().parents[1]
    env = {key: value for key, value in os.environ.items() if key.upper() != "PYTHONPATH"}
    for script in (
        backend / "tools" / "Product" / "chm.py",
        backend / "tools" / "Segmentation" / "lewos_classification.py",
    ):
        run = subprocess.run(
            [
                sys.executable,
                "-c",
                "import importlib.util, sys; "
                "spec = importlib.util.spec_from_file_location('standalone_mod', sys.argv[1]); "
                "mod = importlib.util.module_from_spec(spec); "
                "spec.loader.exec_module(mod)",
                str(script),
            ],
            cwd=str(script.parent),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert run.returncode == 0, f"{script.name} failed standalone import:\n{run.stderr}"
