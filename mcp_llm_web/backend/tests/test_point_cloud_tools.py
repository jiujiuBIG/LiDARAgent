import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import laspy
import numpy as np
import pytest
import rasterio
from pyproj import CRS
from rasterio.transform import from_origin


@pytest.fixture
def cloud(tmp_path):
    path = tmp_path / "sample.laz"
    header = laspy.LasHeader(point_format=7, version="1.4")
    header.add_crs(CRS.from_epsg(32650))
    las = laspy.LasData(header)
    las.add_extra_dim(laspy.ExtraBytesParams(name="treeID", type=np.uint32))
    las.add_extra_dim(laspy.ExtraBytesParams(name="identifier", type=np.uint64))
    las.x = [500000, 500000.5, 500002, 500002]
    las.y = [4000002, 4000001.5, 4000002, 4000000]
    las.z = [10, 14, 30, 21]
    las.intensity = [10, 20, 30, 40]
    las.classification = [2, 5, 5, 2]
    las.return_number = [1, 2, 1, 3]
    las.number_of_returns = [1, 2, 2, 3]
    las.gps_time = [100, 101, 102, 103]
    las.red = [400, 300, 200, 100]
    las.treeID = [0, 17, 23, 0]
    las.identifier = np.array([9223372036854775808, 9223372036854775809, 9223372036854775810, 0], dtype=np.uint64)
    las.write(path)
    return path


def test_point_cloud_info_reports_bounds_and_attribute_statistics(cloud, tmp_path):
    from tools.Preprocessing.point_cloud_tools import inspect_point_cloud

    result = asyncio.run(inspect_point_cloud(str(cloud), str(tmp_path / "report")))
    assert result["status"] == "success", result
    data = result["data"]
    assert data["point_count"] == 4
    assert data["crs"] == "EPSG:32650"
    assert data["bounds"]["x"] == [500000, 500002]
    assert data["classification_counts"] == {"2": 2, "5": 2}
    assert data["return_number_counts"] == {"1": 2, "2": 1, "3": 1}
    assert data["z"]["mean"] == pytest.approx(18.75)
    assert data["z"]["std"] == pytest.approx(np.std([10, 14, 30, 21]))
    assert data["intensity"]["max"] == 40
    assert data["gps_time"]["min"] == 100
    assert "treeID" in data["extra_dimensions"]
    assert json.loads(Path(result["output_path"]).read_text(encoding="utf-8")) == data


@pytest.mark.parametrize(("statistic", "expected"), [
    ("count", 2), ("density", 2), ("z_min", 10), ("z_max", 14),
    ("z_mean", 12), ("z_range", 4), ("z_std", 2),
])
def test_point_cloud_grid_metrics_and_alignment(cloud, tmp_path, statistic, expected):
    from tools.Preprocessing.point_cloud_tools import grid_point_cloud_statistics

    result = asyncio.run(grid_point_cloud_statistics(str(cloud), str(tmp_path), statistic=statistic))
    assert result["status"] == "success", result
    with rasterio.open(result["output_path"]) as grid:
        assert grid.crs.to_epsg() == 32650
        assert grid.transform == from_origin(500000, 4000002, 1, 1)
        values = grid.read(1)
        assert values.shape == (3, 3)
        assert values[0, 0] == expected
        assert np.isnan(values[1, 1])
        assert np.isfinite(values).sum() == 3
    assert result["data"]["point_count"] == 4


@pytest.mark.parametrize(("attribute", "criteria", "indices"), [
    ("classification", {"values": [5]}, [1, 2]),
    ("z", {"minimum": 14, "maximum": 21}, [1, 3]),
    ("intensity", {"minimum": 30}, [2, 3]),
    ("return_number", {"return_mode": "last"}, [0, 1, 3]),
    ("gps_time", {"maximum": 101}, [0, 1]),
    ("treeID", {"minimum": 17}, [1, 2]),
])
def test_extraction_preserves_raw_point_records(cloud, tmp_path, attribute, criteria, indices):
    from tools.Preprocessing.point_cloud_tools import extract_point_cloud_by_attribute

    result = asyncio.run(extract_point_cloud_by_attribute(str(cloud), attribute, str(tmp_path), **criteria))
    assert result["status"] == "success", result
    assert result["data"]["selected_points"] == len(indices)
    source, subset = laspy.read(cloud), laspy.read(result["output_path"])
    assert subset.header.parse_crs() == source.header.parse_crs()
    assert subset.header.point_format == source.header.point_format
    np.testing.assert_array_equal(subset.points.array, source.points.array[indices])
    np.testing.assert_array_equal(subset.header.scales, source.header.scales)
    np.testing.assert_array_equal(subset.header.offsets, source.header.offsets)


def test_invalid_grid_and_empty_extraction_publish_no_files(cloud, tmp_path):
    from tools.Preprocessing.point_cloud_tools import extract_point_cloud_by_attribute, grid_point_cloud_statistics

    target = tmp_path / "output"
    grid = asyncio.run(grid_point_cloud_statistics(str(cloud), str(target), resolution=0.0001))
    wrong_crs = asyncio.run(grid_point_cloud_statistics(str(cloud), str(target), input_crs="EPSG:32651"))
    empty = asyncio.run(extract_point_cloud_by_attribute(str(cloud), "classification", str(target), values=[99]))
    for result in (grid, wrong_crs, empty):
        assert result["status"] == "error"
        assert result["output_path"] is None
    assert not list(target.glob("*"))


def test_decimal_grid_keeps_projected_cell_boundaries_and_requires_known_crs(tmp_path):
    from tools.Preprocessing.point_cloud_tools import grid_point_cloud_statistics

    source = tmp_path / "boundary.las"
    header = laspy.LasHeader()
    header.offsets = np.array([500000, 4000000, 0])
    las = laspy.LasData(header)
    las.x = [500000.2, 500000.3, 500000.4, 500000.5]
    las.y = [4000000.3, 4000000.2, 4000000.1, 4000000]
    las.z = [10] * 4
    las.write(source)
    rejected = asyncio.run(grid_point_cloud_statistics(str(source), str(tmp_path), resolution=0.1))
    assert rejected["status"] == "error" and rejected["output_path"] is None
    result = asyncio.run(grid_point_cloud_statistics(str(source), str(tmp_path), resolution=0.1, input_crs="EPSG:32650"))
    assert result["status"] == "success", result
    with rasterio.open(result["output_path"]) as grid:
        assert grid.crs.to_epsg() == 32650
        assert grid.shape == (4, 4)
        assert np.isfinite(grid.read(1)).sum() == 4
        np.testing.assert_array_equal(grid.read(1).diagonal(), [1, 1, 1, 1])


@pytest.mark.parametrize("criteria", [{"minimum": 9223372036854775809, "maximum": 9223372036854775809},
                                      {"values": [-1, 9223372036854775809]}])
def test_extraction_compares_uint64_extra_attributes_exactly(tmp_path, criteria):
    from tools.Preprocessing.point_cloud_tools import extract_point_cloud_by_attribute

    source = tmp_path / "extra.las"
    las = laspy.LasData(laspy.LasHeader(point_format=3, version="1.2"))
    las.add_extra_dim(laspy.ExtraBytesParams(name="identifier", type=np.uint64))
    las.x = [0, 1, 2]
    las.identifier = np.array([9223372036854775808, 9223372036854775809, 9223372036854775810], dtype=np.uint64)
    las.write(source)
    result = asyncio.run(extract_point_cloud_by_attribute(str(source), "identifier", str(tmp_path), **criteria))
    assert result["status"] == "success", result
    assert np.asarray(laspy.read(result["output_path"]).identifier).tolist() == [9223372036854775809]


def test_web_tool_catalog_invocation_and_download_use_selected_file(cloud, tmp_path, monkeypatch):
    from app.api.chat import normal_result_file, reusable_result_file
    from app.core.config import settings
    from app.services.agent_service import agent_service
    from app.services.llm_service import llm_service
    from app.services.mcp_service import MCPService, mcp_service

    target = tmp_path / "results"
    monkeypatch.setattr(settings, "RESULTS_DIR", target)
    cloud = cloud.rename(cloud.with_name(f"{'a' * 45}.laz"))
    context = [{"id": "upload", "filename": cloud.name, "file_path": str(cloud)}]

    async def call_tools():
        service = MCPService()
        try:
            await service.connect_to_server(str(settings.MCP_TOOLS_DIR / "Preprocessing/point_cloud_tools.py"))
            expected = {
                "inspect_point_cloud": ({}, ".json"),
                "grid_point_cloud_statistics": ({"resolution": 2, "statistic": "density"}, ".tif"),
                "extract_point_cloud_by_attribute": ({"attribute": "classification", "values": [5]}, ".laz"),
            }
            assert {tool["name"] for tool in service.get_tool_catalog()} == set(expected)
            for name, (arguments, suffix) in expected.items():
                result = await service.call_tool(name, "", context, {
                    **arguments, "file_path": "wrong.las", "output_path": str(tmp_path / "wrong"),
                })
                assert result["status"] == "success", result
                message = SimpleNamespace(role="assistant", tool_results=json.dumps([{"tool": name, "result": result}]))
                path = normal_result_file(message)
                assert path is not None and path.is_relative_to(target) and path.suffix == suffix
                if suffix == ".tif":
                    assert result["data"]["resolution"] == 2
                    with rasterio.open(path) as grid:
                        assert grid.read(1)[0, 0] == 0.5
                if suffix == ".laz":
                    assert result["data"]["selected_points"] == 2
                    assert reusable_result_file(message) == (path, "point_cloud")
                    reused = await service.call_tool("inspect_point_cloud", "", [{"file_path": str(path)}])
                    assert reused["data"]["classification_counts"] == {"5": 2}
            result = await service.call_tool("inspect_point_cloud", "", [], {"file_path": str(cloud)})
            assert result["status"] == "error"
            assert not (tmp_path / "wrong").exists()
            exact = await service.call_tool("extract_point_cloud_by_attribute", "", context, {
                "attribute": "identifier", "minimum": 9223372036854775809, "maximum": 9223372036854775809,
            })
            assert exact["status"] == "success", exact
            assert laspy.read(exact["output_path"]).identifier.tolist() == [9223372036854775809]

            async def complete(messages):
                if messages[0]["content"].startswith("You are a router"):
                    return {"content": json.dumps({
                        "tool_name": "grid_point_cloud_statistics", "reason": "指定网格点密度",
                        "arguments": {"resolution": 2, "statistic": "density", "file_path": "wrong.las"},
                    })}
                return {"content": "处理完成"}

            monkeypatch.setattr(llm_service, "chat_complete", complete)
            monkeypatch.setattr(mcp_service, "all_tools", service.all_tools)
            result = await agent_service.process_message("按 2 米网格生成点密度", [], context)
            assert result["tool_results"][0]["result"]["status"] == "success"
            assert result["tool_data"]["resolution"] == 2
            assert result["tool_data"]["statistic"] == "density"
        finally:
            await service.cleanup()

    asyncio.run(call_tools())
