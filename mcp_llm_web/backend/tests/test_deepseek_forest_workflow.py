import asyncio
import json
from pathlib import Path
from zipfile import ZipFile

import httpx
import laspy
import numpy as np
import pytest
import rasterio
from openai import AsyncOpenAI
from pyproj import CRS
from rasterio.transform import from_origin

from app.services.agent_service import agent_service
from app.services.forest_agents import PreprocessingAgent
from app.services.forest_agents import ForestParameterAgent
from app.services.llm_service import llm_service
from app.services.mcp_service import AUTO_SEGMENTATION_TOOL, PYCROWN_TOOL, WATERSHED_TOOL, mcp_service, settings
from tools.Segmentation.point_instances import write_instance_cloud


@pytest.mark.parametrize("with_registered_chm", [False, True])
def test_deepseek_runs_mcp_and_downloads_combined_forest_results(tmp_path, monkeypatch, with_registered_chm):
    source = tmp_path / "source.las"
    input_cloud = laspy.create(point_format=6, file_version="1.4")
    crs = CRS.from_epsg(32650)
    input_cloud.header.add_crs(crs)
    input_cloud.x = [500000, 500001.5]
    input_cloud.y = [4400000, 4400001.5]
    input_cloud.add_extra_dim(laspy.ExtraBytesParams(name="HeightAboveGround", type=np.float64))
    input_cloud.HeightAboveGround = [0, 1.4]
    input_cloud.write(source)
    inputs = [{"id": "test", "filename": source.name, "file_path": str(source)}]
    if with_registered_chm:
        chm = tmp_path / "plot_CHM.tif"
        with rasterio.open(chm, "w", driver="GTiff", width=4, height=4, count=1,
                           dtype="float32", crs=crs, transform=from_origin(500000, 4400004, 1, 1)) as raster:
            raster.write(np.ones((4, 4), dtype=np.float32), 1)
        inputs.append({"id": "chm", "filename": chm.name, "file_path": str(chm)})
    results = tmp_path / "results"
    results.mkdir()
    cloud = results / "tree_instances.las"
    cloud.write_bytes(b"LASF")
    archive = results / "segmentation.zip"
    with ZipFile(archive, "w") as output:
        output.write(cloud, cloud.name)

    requests = []

    def api(request):
        body = json.loads(request.content)
        requests.append(body)
        index = len(requests)
        message = {"role": "assistant", "content": "分析完成"}
        finish_reason = "stop"
        if index <= 2:
            name, args = (
                ("inspect_point_cloud", {}) if index == 1
                else ("analyze_forest", {"segmentation_tool": WATERSHED_TOOL})
            )
            message.update(content=None, tool_calls=[{
                "id": f"call_{index}", "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }])
            finish_reason = "tool_calls"
        return httpx.Response(200, json={"choices": [{"index": 0, "message": message, "finish_reason": finish_reason}]})

    calls = []

    async def mcp(name, query, file_context, **kwargs):
        input_path = Path(file_context[0]["file_path"])
        calls.append((name, input_path))
        if name == "inspect_point_cloud":
            mcp_service.parse_point_cloud_tool_args(file_context, {}, {})
            return {"status": "success", "data": {"point_count": 20}}
        if name == WATERSHED_TOOL:
            assert file_context == inputs
            return {"status": "success", "output_path": str(archive), "data": {"point_instance_export": {}}}
        table = results / f"{name}.csv"
        table.write_text("tree_id,value\n1,4\n", encoding="utf-8")
        return {"status": "success", "output_path": str(table), "data": {"tree_count": 1}}

    monkeypatch.setattr(settings, "LLM_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setattr(settings, "RESULTS_DIR", results)
    monkeypatch.setattr(llm_service, "client", AsyncOpenAI(
        base_url="https://api.deepseek.com", api_key="test",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(api)),
    ))
    monkeypatch.setattr(mcp_service, "all_tools", {
        name: {} for name in ("inspect_point_cloud", WATERSHED_TOOL,
                             "extract_tree_height", "extract_tree_crown", "extract_forest_dbh")
    })
    monkeypatch.setattr(mcp_service, "call_tool", mcp)

    result = asyncio.run(agent_service.process_message(
        "先检查点云，然后分水岭分割并提取树高、冠幅、胸径。", [],
        inputs,
    ))

    assert requests[0]["thinking"] == {"type": "disabled"}
    assert "配准的 CHM" in requests[0]["messages"][0]["content"]
    assert requests[1]["messages"][-1]["tool_call_id"] == "call_1"
    assert requests[2]["messages"][-1]["tool_call_id"] == "call_2"
    assert all(
        str(tmp_path) not in message.get("content", "")
        for request in requests for message in request["messages"]
        if isinstance(message.get("content"), str)
    )
    assert calls == [("inspect_point_cloud", source), (WATERSHED_TOOL, source),
                     ("extract_tree_height", cloud), ("extract_tree_crown", cloud),
                     ("extract_forest_dbh", cloud)]
    assert result["content"] == "分析完成"
    roles = result["tool_data"]["workflow"]
    assert [role["agent"] for role in roles] == ["preprocessing", "segmentation", "parameters"]
    assert roles[0]["available_hag"] == "HeightAboveGround"
    assert roles[0]["reused"] == (["CHM"] if with_registered_chm else [])
    assert roles[1]["tool"] == WATERSHED_TOOL
    with ZipFile(result["output_path"]) as output:
        assert set(output.namelist()) == {
            "tree_instances.las", "tree_height.csv", "tree_crown.csv", "tree_dbh.csv",
        }


def test_las_export_keeps_more_than_255_tree_ids_and_source_classes(tmp_path):
    source = tmp_path / "unsegmented.las"
    target = tmp_path / "instances.las"
    cloud = laspy.create(point_format=6, file_version="1.4")
    cloud.add_extra_dim(laspy.ExtraBytesParams(name="treeID", type=np.int32))
    point_numbers = np.arange(303, dtype=np.int32)
    cloud.X = point_numbers
    cloud.classification = np.full(303, 5, dtype=np.uint8)
    cloud.classification[0] = 2
    cloud.treeID = point_numbers + 400
    cloud.write(source)
    labels = point_numbers.copy()
    heights = np.full(303, 1.3)
    heights[-1] = np.nan

    write_instance_cloud(source, target, heights, labels)

    instances = laspy.read(target)
    expected = point_numbers.copy()
    expected[-1] = 0
    np.testing.assert_array_equal(instances.lidaragent_tree_id, expected)
    np.testing.assert_array_equal(instances.classification, cloud.classification)
    np.testing.assert_array_equal(instances.treeID, cloud.treeID)
    np.testing.assert_array_equal(instances.X, cloud.X)
    assert instances.lidaragent_tree_id.dtype == np.dtype("int32")


def test_instance_export_reuses_the_canonical_height_field(tmp_path):
    source = tmp_path / "already_normalized.las"
    target = tmp_path / "instances.las"
    cloud = laspy.create(point_format=6, file_version="1.4")
    cloud.X = [0, 1, 2]
    cloud.classification = [2, 5, 5]
    cloud.add_extra_dim(laspy.ExtraBytesParams(name="lidaragent_hag", type=np.float64))
    cloud.lidaragent_hag = [0.0, 1.3, np.nan]
    cloud.write(source)

    write_instance_cloud(source, target, np.array([0.0, 1.5, 2.0]), np.array([1, 2, 3]))

    instances = laspy.read(target)
    np.testing.assert_array_equal(instances.lidaragent_hag, cloud.lidaragent_hag)
    np.testing.assert_array_equal(instances.lidaragent_tree_id, [0, 2, 0])


def test_large_forest_parameters_keep_complete_trees_in_bounded_batches(tmp_path, monkeypatch):
    source = tmp_path / "tree_instances.las"
    cloud = laspy.create(point_format=6, file_version="1.4")
    cloud.add_extra_dims([
        laspy.ExtraBytesParams(name="lidaragent_tree_id", type=np.int32),
        laspy.ExtraBytesParams(name="lidaragent_hag", type=np.float64),
    ])
    cloud.X = np.arange(12)
    cloud.lidaragent_tree_id = [1, 2, 3, 4, 3, 1, 2, 0, 3, 1, 4, 0]
    cloud.lidaragent_hag = np.arange(12)
    cloud.write(source)
    (tmp_path / "tree_summary.csv").write_text("tree_id,point_count\n1,3\n2,2\n3,3\n4,2\n", encoding="utf-8")
    monkeypatch.setattr(settings, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(settings, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(settings, "FOREST_PARAMETER_BATCH_POINTS", 5, raising=False)
    seen = []

    async def call(name, query, files):
        batch = laspy.read(files[0]["file_path"])
        ids = np.asarray(batch.lidaragent_tree_id)
        assert len(ids) <= 5
        orders = {tree: batch.X[ids == tree].tolist() for tree in np.unique(ids)}
        seen.append(orders)
        output = tmp_path / f"height_{len(seen)}.csv"
        lines = ["treeid,tree_height_m"] + [f"{tree},{max(rows)}" for tree, rows in orders.items()]
        output.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return {"status": "success", "output_path": str(output), "data": {"tree_count": len(orders)}}

    monkeypatch.setattr(mcp_service, "call_tool", call)
    result = asyncio.run(ForestParameterAgent().run(source, "测树高", ["height"], tiled_point_count=12))
    assert seen == [{1: [0, 5, 9], 2: [1, 6]}, {3: [2, 4, 8], 4: [3, 10]}]
    assert result.statuses == {"树高": "success"}
    assert result.entries[0]["result"]["data"]["tree_count"] == 4
    assert result.tables["tree_height.csv"].read_text(encoding="utf-8").splitlines() == [
        "treeid,tree_height_m", "1,9", "2,6", "3,8", "4,10",
    ]


@pytest.mark.parametrize("registered", [True, False])
def test_preprocessing_reuses_only_a_registered_chm(tmp_path, registered):
    crs = CRS.from_epsg(32650)
    source = tmp_path / "source.las"
    cloud = laspy.create(point_format=6, file_version="1.4")
    cloud.header.add_crs(crs)
    cloud.x = [500000.0, 500008.0]
    cloud.y = [4400000.0, 4400008.0]
    cloud.write(source)
    chm = tmp_path / "plot_CHM.tif"
    left = 500000 if registered else 501000
    with rasterio.open(chm, "w", driver="GTiff", width=10, height=10, count=1,
                       dtype="float32", crs=crs, transform=from_origin(left, 4400010, 1, 1)) as raster:
        raster.write(np.ones((10, 10), dtype=np.float32), 1)
    files = [{"file_path": str(path), "filename": path.name} for path in (source, chm)]
    preprocessing = PreprocessingAgent()
    engines = [AUTO_SEGMENTATION_TOOL, PYCROWN_TOOL]

    if not registered:
        with pytest.raises(ValueError, match="范围未覆盖"):
            preprocessing.prepare(files, AUTO_SEGMENTATION_TOOL, engines)
        return

    prepared = preprocessing.prepare(files, AUTO_SEGMENTATION_TOOL, engines)
    assert prepared.engine == PYCROWN_TOOL
    assert prepared.files == files
    assert prepared.reused_chm


def test_non_tiled_large_cloud_batches_oversized_tree_and_cleans_intermediate_csvs(tmp_path, monkeypatch):
    source = tmp_path / "tree_instances.las"
    cloud = laspy.create(point_format=6, file_version="1.4")
    cloud.add_extra_dims([
        laspy.ExtraBytesParams(name="lidaragent_tree_id", type=np.int32),
        laspy.ExtraBytesParams(name="lidaragent_hag", type=np.float64),
    ])
    cloud.X = np.arange(10)
    # Tree 1 has 6 points (> batch limit 4), Tree 2 has 2 points, Tree 3 has 2 points.
    cloud.lidaragent_tree_id = [1, 1, 1, 1, 1, 1, 2, 2, 3, 3]
    cloud.lidaragent_hag = np.arange(10, dtype=np.float64)
    cloud.write(source)
    (tmp_path / "tree_summary.csv").write_text("tree_id,point_count\n1,6\n2,2\n3,2\n", encoding="utf-8")
    monkeypatch.setattr(settings, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(settings, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(settings, "FOREST_PARAMETER_BATCH_POINTS", 4, raising=False)
    batch_csvs = []
    seen_trees = []

    async def call(name, query, files):
        batch = laspy.read(files[0]["file_path"])
        ids = np.asarray(batch.lidaragent_tree_id)
        trees = sorted(int(tree) for tree in np.unique(ids) if tree > 0)
        seen_trees.append(trees)
        batch_dir = tmp_path / f"batch_out_{len(seen_trees)}"
        batch_dir.mkdir()
        output = batch_dir / "height.csv"
        lines = ["treeid,tree_height_m"] + [f"{tree},{float(tree)}" for tree in trees]
        output.write_text("\n".join(lines) + "\n", encoding="utf-8")
        batch_csvs.append(output)
        return {"status": "success", "output_path": str(output), "data": {"tree_count": len(trees)}}

    monkeypatch.setattr(mcp_service, "call_tool", call)
    # tiled_point_count=0 (non-tiled path) should still trigger batching via LAS header point_count.
    result = asyncio.run(ForestParameterAgent().run(source, "测树高", ["height"]))
    assert seen_trees == [[1], [2, 3]]
    assert result.statuses == {"树高": "success"}
    assert result.tables["tree_height.csv"].is_file()
    assert all(not path.exists() for path in batch_csvs)
    assert all(not path.parent.exists() for path in batch_csvs)


def test_instance_export_reuses_case_insensitive_height_field(tmp_path):
    source = tmp_path / "upper_hag.las"
    target = tmp_path / "instances.las"
    cloud = laspy.create(point_format=6, file_version="1.4")
    cloud.X = [0, 1]
    cloud.classification = [2, 5]
    cloud.add_extra_dim(laspy.ExtraBytesParams(name="LIDARAGENT_HAG", type=np.float64))
    cloud.LIDARAGENT_HAG = [0.0, 2.5]
    cloud.write(source)

    write_instance_cloud(source, target, np.array([0.0, 9.9]), np.array([1, 2]))

    instances = laspy.read(target)
    np.testing.assert_array_equal(instances.LIDARAGENT_HAG, [0.0, 2.5])
    np.testing.assert_array_equal(instances.lidaragent_tree_id, [0, 2])
    assert sum(name.lower() == "lidaragent_hag" for name in instances.point_format.dimension_names) == 1


def test_analyze_forest_skips_redundant_tiled_zip_and_packages_async(tmp_path, monkeypatch):
    from app.services.deepseek_workflow import analyze_forest

    source = tmp_path / "source.las"
    cloud = laspy.create(point_format=6, file_version="1.4")
    cloud.X = [0, 10]
    cloud.Y = [0, 10]
    cloud.write(source)
    results = tmp_path / "results"
    results.mkdir()
    instance_las = results / "tree_instances.las"
    instance_las.write_bytes(b"LASF")
    summary_csv = results / "tree_summary.csv"
    summary_csv.write_text("tree_id,point_count\n1,2\n", encoding="utf-8")
    monkeypatch.setattr(settings, "RESULTS_DIR", results)

    seen_skip = []

    async def fake_segment(tool_name, query, files, args, *, skip_tiled_archive=False):
        seen_skip.append(skip_tiled_archive)
        return {
            "status": "success",
            "output_path": str(instance_las),
            "message": "完成 1 块分析，合并得到 1 棵单木。",
            "data": {"tiled": {"point_count": 2, "tile_count": 1}, "routing": {"selected_tool": tool_name}},
        }

    async def fake_mcp(name, query, files):
        table = results / f"{name}.csv"
        table.write_text("treeid,tree_height_m\n1,5.0\n", encoding="utf-8")
        return {"status": "success", "output_path": str(table), "data": {"tree_count": 1}}

    monkeypatch.setattr(mcp_service, "call_tool", fake_mcp)
    _, combined = asyncio.run(analyze_forest(
        "分水岭分割并提取树高",
        [{"id": "f1", "filename": source.name, "file_path": str(source)}],
        {"segmentation_tool": WATERSHED_TOOL, "metrics": ["height"]},
        fake_segment,
        [WATERSHED_TOOL],
    ))

    assert seen_skip == [True]
    assert combined["status"] == "success"
    with ZipFile(combined["output_path"]) as output:
        assert set(output.namelist()) == {"tree_instances.las", "tree_summary.csv", "tree_height.csv"}


@pytest.mark.parametrize("needs_tree_extraction", [False, True])
def test_deepseek_analyze_forest_passes_parameters_and_packages_structure(tmp_path, monkeypatch, needs_tree_extraction):
    from app.services import forest_agents
    from app.services.mcp_service import ATTRIBUTE_EXTRACTION_TOOL, LEWOS_TOOL, QSM_TOOL

    source = tmp_path / "source.las"
    cloud = laspy.create(point_format=6, file_version="1.4")
    cloud.header.add_crs(CRS.from_epsg(32650))
    cloud.X = [0, 10]
    cloud.Y = [0, 10]
    cloud.write(source)
    results = tmp_path / "results"
    results.mkdir()
    instances = results / "tree_instances.las"
    cloud.add_extra_dim(laspy.ExtraBytesParams(name="lidaragent_tree_id", type="i4"))
    cloud.lidaragent_tree_id = [7, 7]
    cloud.write(instances)
    extracted = results / "selected_trees.las"
    if needs_tree_extraction:
        monkeypatch.setattr(forest_agents, "LEWOS_MAX_POINTS", 1)
        cloud.points = cloud.points[:1]
        cloud.write(extracted)
    lewos = results / "leaf_wood.zip"
    leaf_las = results / "leaf_wood.las"
    leaf_las.write_bytes(instances.read_bytes())
    qsm = results / "qsm_results.zip"
    for archive in (lewos, qsm):
        with ZipFile(archive, "w"):
            pass
    monkeypatch.setattr(settings, "RESULTS_DIR", results)
    monkeypatch.setattr(settings, "LLM_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setattr(mcp_service, "all_tools", {name: {} for name in (WATERSHED_TOOL, LEWOS_TOOL, QSM_TOOL)})
    arguments = {"segmentation_tool": WATERSHED_TOOL, "chm_resolution_m": .75,
                 "min_distance_m": 1.5, "structure": "qsm", "ft_threshold": .15, "tree_ids": [7]}
    requests = []

    def api(request):
        body = json.loads(request.content)
        requests.append(body)
        message = {"role": "assistant", "content": "分析完成"}
        if len(requests) == 1:
            assert "ALS" in body["messages"][0]["content"] and QSM_TOOL in body["messages"][0]["content"]
            workflow = next(tool for tool in body["tools"] if tool["function"]["name"] == "analyze_forest")
            assert set(arguments) <= set(workflow["function"]["parameters"]["properties"])
            message.update(content=None, tool_calls=[{"id": "call_1", "type": "function", "function": {
                "name": "analyze_forest", "arguments": json.dumps(arguments),
            }}])
        return httpx.Response(200, json={"choices": [{"index": 0, "message": message,
                                                    "finish_reason": "tool_calls" if len(requests) == 1 else "stop"}]})

    calls = []

    async def call(tool, query, files, *, arguments, **kwargs):
        calls.append((tool, Path(files[0]["file_path"]), arguments))
        path = {WATERSHED_TOOL: instances, LEWOS_TOOL: lewos, QSM_TOOL: qsm,
                ATTRIBUTE_EXTRACTION_TOOL: extracted}[tool]
        return {"status": "success", "output_path": str(path), "data": {}}

    monkeypatch.setattr(llm_service, "client", AsyncOpenAI(base_url="https://api.deepseek.com", api_key="test",
                            http_client=httpx.AsyncClient(transport=httpx.MockTransport(api))))
    monkeypatch.setattr(mcp_service, "call_tool", call)
    result = asyncio.run(agent_service.process_message("分割样地并建模第7棵树", [], [{"file_path": str(source)}]))
    expected = [(WATERSHED_TOOL, source, {"chm_resolution_m": .75, "min_distance_m": 1.5})]
    if needs_tree_extraction:
        expected.append((ATTRIBUTE_EXTRACTION_TOOL, instances, {"attribute": "lidaragent_tree_id", "values": [7]}))
    expected.extend([
        (LEWOS_TOOL, extracted if needs_tree_extraction else instances, {"tree_ids": [7], "ft_threshold": .15}),
        (QSM_TOOL, leaf_las, {"tree_ids": [7]}),
    ])
    assert calls == expected
    assert result["tool_results"][0]["result"]["status"] == "success"
    with ZipFile(result["output_path"]) as archive:
        assert set(archive.namelist()) == {"tree_instances.las", "leaf_wood.zip", "qsm_results.zip"}


def test_analyze_forest_preserves_structure_options_when_tiling_waits(tmp_path):
    from app.services.deepseek_workflow import analyze_forest

    source = tmp_path / "large.las"
    cloud = laspy.create(point_format=6, file_version="1.4")
    cloud.X = [0, 10]
    cloud.Y = [0, 10]
    cloud.write(source)

    async def segment(tool, query, files, args, **kwargs):
        assert args == {"chm_resolution_m": .75}
        return {"status": "needs_confirmation", "data": {"pending_confirmation": {"processing_mode": "tiled"}}}

    arguments = {"segmentation_tool": WATERSHED_TOOL, "structure": "qsm", "tree_ids": [7],
                 "ft_threshold": .15, "chm_resolution_m": .75, "metrics": []}
    _, result = asyncio.run(analyze_forest("分块后建模第7棵树", [{"file_path": str(source)}],
                                           arguments, segment, [WATERSHED_TOOL]))
    assert result["data"]["pending_confirmation"]["forest_arguments"] == arguments
