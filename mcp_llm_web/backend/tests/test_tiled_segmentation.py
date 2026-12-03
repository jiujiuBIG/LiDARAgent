import asyncio
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import laspy
import numpy as np
import pytest
from fastapi import FastAPI, HTTPException
from pyproj import CRS

from app.api import chat, files
from app.api.chat import pending_large_cloud_confirmation_from_history
from app.services.agent_service import AgentService, confirms_tiled_segmentation, resumes_tiled_segmentation
from app.services.mcp_service import WATERSHED_TOOL, mcp_service


def test_upload_reads_bounded_blocks_and_discards_oversize(tmp_path, monkeypatch):
    class Upload:
        filename = "forest.las"

        async def read(self, size=-1):
            assert size > 0
            return next(self.parts)

    async def record(**kwargs):
        return SimpleNamespace(id=kwargs["file_id"], **kwargs)

    monkeypatch.setattr(files.settings, "UPLOADS_DIR", tmp_path)
    monkeypatch.setattr(files.settings, "MAX_UPLOAD_SIZE", 6)
    monkeypatch.setattr(files.db_service, "add_file", record)
    upload = Upload()
    upload.parts = iter((b"abc", b"def", b""))
    result = asyncio.run(files.upload_file(upload))
    assert result["file_size"] == 6
    (saved,) = tmp_path.iterdir()
    assert saved.read_bytes() == b"abcdef"
    upload.parts = iter((b"abc", b"defg"))
    with pytest.raises(HTTPException) as exc:
        asyncio.run(files.upload_file(upload))
    assert exc.value.status_code == 400
    assert list(tmp_path.iterdir()) == [saved]


def test_chunked_http_upload_stops_reading_at_the_multipart_budget(tmp_path, monkeypatch):
    app = FastAPI()
    app.include_router(files.files_router)
    monkeypatch.setattr(files.settings, "UPLOADS_DIR", tmp_path)
    monkeypatch.setattr(files.settings, "MAX_UPLOAD_SIZE", 8)
    monkeypatch.setattr(files, "MULTIPART_OVERHEAD_BYTES", 256, raising=False)
    scope = {
        "type": "http", "http_version": "1.1", "method": "POST", "scheme": "http",
        "path": "/files/upload", "raw_path": b"/files/upload", "root_path": "", "query_string": b"",
        "headers": [(b"content-type", b"multipart/form-data; boundary=sample")],
        "client": ("test", 123), "server": ("test", 80),
    }
    bodies = [
        b'--sample\r\nContent-Disposition: form-data; name="file"; filename="sample.las"\r\n\r\n',
        b"a" * 300,
        b"\r\n--sample--\r\n",
    ]
    requests, response = [], []

    async def receive():
        requests.append(len(requests))
        index = requests[-1]
        return {"type": "http.request", "body": bodies[index], "more_body": index < 2}

    async def send(message):
        response.append(message)

    asyncio.run(app(scope, receive, send))
    assert response[0]["status"] == 400
    assert requests == [0, 1]
    assert not list(tmp_path.iterdir())


def test_tiled_segmentation_resumes_and_merges_across_original_rows(tmp_path):
    from tools.Segmentation.tiled_segmentation import run_tiled_segmentation

    source = tmp_path / "source.laz"
    las = laspy.create(point_format=6, file_version="1.4")
    las.header.add_crs(CRS.from_epsg(32650))
    x = np.array([9, 10, 11, 12, 8, 1, 17, 3, 16, 5, 10])
    las.x = x
    las.y = np.ones(len(x))
    las.z = np.full(len(x), 2)
    las.classification = [5] * (len(x) - 1) + [2]
    las.add_extra_dim(laspy.ExtraBytesParams(name="treeID", type=np.int32))
    las.treeID = range(100, 100 + len(x))
    las.add_extra_dim(laspy.ExtraBytesParams(name="scaled_raw", type=np.uint64, scales=[2], offsets=[10]))
    las.points.array["scaled_raw"] = np.uint64(2**61) + np.arange(len(x), dtype=np.uint64)
    las.write(source)
    calls = []

    async def segment(tile, directory):
        calls.append(tile.name)
        if len(calls) == 2:
            raise RuntimeError("temporary failure")
        cloud = laspy.read(tile)
        tags = np.where((cloud.x >= 8) & (cloud.x <= 12), 7, 11)
        if np.any(cloud.x > 14):
            tags = np.where(tags == 7, 42, 73)
        cloud.add_extra_dims([
            laspy.ExtraBytesParams(name="lidaragent_tree_id", type=np.int32),
            laspy.ExtraBytesParams(name="lidaragent_hag", type=np.float64),
        ])
        cloud.lidaragent_tree_id = tags
        cloud.lidaragent_hag = np.full(len(cloud.points), 1.3)
        result = directory / "tree_instances.las"
        cloud.write(result)
        return result

    arguments = (source, tmp_path / "cache", tmp_path / "results", segment)
    options = dict(tile_width=10, overlap=3, max_points=30)
    with pytest.raises(RuntimeError, match="temporary failure"):
        asyncio.run(run_tiled_segmentation(*arguments, **options))
    result = asyncio.run(run_tiled_segmentation(*arguments, **options))
    assert result["reused_tiles"] == 1
    assert len(calls) == 3
    assert set(result) >= {"cloud", "summary", "tree_count", "tile_count"}
    merged = laspy.read(result["cloud"])
    np.testing.assert_array_equal(merged.X, las.X)
    np.testing.assert_array_equal(merged.treeID, las.treeID)
    np.testing.assert_array_equal(merged.points.array["scaled_raw"], las.points.array["scaled_raw"])
    np.testing.assert_array_equal(merged.classification, las.classification)
    assert merged.header.parse_crs() == las.header.parse_crs()
    ids = np.asarray(merged.lidaragent_tree_id)
    assert ids[-1] == 0
    assert len(set(ids[:5])) == 1
    assert len(set(ids[:-1])) == 3
    with Path(result["summary"]).open(newline="", encoding="utf-8") as stream:
        assert {int(row["tree_id"]) for row in csv.DictReader(stream)} == {1, 2, 3}


def test_tiled_confirmation_keeps_the_original_file_and_tool(tmp_path, monkeypatch):
    source = tmp_path / "selected.las"
    other = tmp_path / "other.las"
    source.touch()
    other.touch()
    calls = []

    async def segment(tool, message, context, **kwargs):
        calls.append((tool, context[0]["file_path"], kwargs))
        return {"status": "success", "message": "done"}

    monkeypatch.setattr(mcp_service, "call_tool", segment)
    pending = {"processing_mode": "tiled", "file_path": str(source), "requested_tool": WATERSHED_TOOL,
               "segment_arguments": {"sigma_m": 0.42}}
    agent = AgentService()
    for path in (other, source):
        response = asyncio.run(agent.process_message(
            "确认分块", [], [{"id": "upload", "file_path": str(path)}],
            pending_large_cloud_confirmation=pending,
        ))
        if path == other:
            assert response["tool_data"]["pending_confirmation"] == pending
    assert calls == [(WATERSHED_TOOL, str(source), {
        "arguments": {"sigma_m": 0.42}, "large_cloud_confirmed": True, "force_tiling": True,
    })]


def test_tiled_retry_restores_failed_job_and_confirmation_is_not_inferred_from_questions():
    assert confirms_tiled_segmentation("我确认分块。")
    assert not confirms_tiled_segmentation("确认分块吗？")
    assert not confirms_tiled_segmentation("确认分块前能告诉我预计多久吗？")
    pending = {"processing_mode": "tiled", "action": "retry", "file_path": "D:/input.las",
               "requested_tool": WATERSHED_TOOL, "approved": True}
    message = SimpleNamespace(role="assistant", tool_results=json.dumps([{
        "result": {"status": "error", "data": {"pending_confirmation": pending}}
    }]))
    stored = pending_large_cloud_confirmation_from_history([message])
    assert stored == pending
    assert resumes_tiled_segmentation("重试分块", stored)
    assert not resumes_tiled_segmentation("重试分块可以吗？", stored)


@pytest.mark.parametrize("confirmed,query", [(False, "请单木分割"), (True, "确认分块吗？")])
def test_large_tiling_prompts_before_dispatch(tmp_path, monkeypatch, confirmed, query):
    from app.services import tiled_workflow

    source = tmp_path / "large.las"
    source.touch()
    monkeypatch.setattr(tiled_workflow, "inspect_input_file", lambda _: {
        "point_count": 100_000_001, "bbox_density_pts_m2": 50,
    })
    pending = asyncio.run(tiled_workflow.maybe_run_tiled(
        None, WATERSHED_TOOL, query, {"file_path": str(source)}, confirmed=confirmed, force_tiling=False,
    ))
    assert pending["status"] == "needs_confirmation"
    assert pending["data"]["pending_confirmation"]["processing_mode"] == "tiled"


def test_retry_restores_a_reusable_las_from_the_same_chat(tmp_path, monkeypatch):
    source = tmp_path / "normal.las"
    source.touch()
    monkeypatch.setattr(chat.settings, "RESULTS_DIR", tmp_path)
    calls = []

    async def get_message(session_id, message_id):
        calls.append((session_id, message_id))
        return SimpleNamespace(role="assistant", tool_results=json.dumps([{
            "tool": "estimate_point_cloud_normals",
            "result": {"status": "success", "output_path": str(source)},
        }]))

    monkeypatch.setattr(chat.db_service, "get_message", get_message)
    result = asyncio.run(chat._restore_tiled_source("same-chat", {
        "file_id": "result:12", "file_path": str(source),
    }))
    assert calls == [("same-chat", 12)]
    assert result["file_path"] == str(source)
    assert result["forest_input_kind"] == "point_cloud"


def test_layout_shrinks_dense_tiles_before_dispatch(tmp_path):
    from tools.Segmentation.tiled_segmentation import run_tiled_segmentation

    source = tmp_path / "dense.las"
    las = laspy.create(point_format=6, file_version="1.4")
    las.header.add_crs(CRS.from_epsg(32650))
    las.x = np.arange(1.0, 31)
    las.y = np.ones(30)
    las.z = np.full(30, 2)
    las.write(source)
    counts = []

    async def segment(tile, folder):
        cloud = laspy.read(tile)
        counts.append(len(cloud.points))
        cloud.add_extra_dims([
            laspy.ExtraBytesParams(name="lidaragent_tree_id", type=np.int32),
            laspy.ExtraBytesParams(name="lidaragent_hag", type=np.float64),
        ])
        cloud.lidaragent_tree_id = np.ones(len(cloud.points), dtype=np.int32)
        cloud.lidaragent_hag = np.full(len(cloud.points), 2)
        predicted = folder / "result.las"
        cloud.write(predicted)
        return predicted

    result = asyncio.run(run_tiled_segmentation(
        source, tmp_path / "cache", tmp_path / "results", segment,
        tile_width=20, overlap=2, max_points=12,
    ))
    assert len(counts) == result["tile_count"]
    assert max(counts) <= 12
    assert 2 < result["tile_width_m"] < 20
