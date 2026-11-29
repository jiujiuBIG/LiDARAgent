import asyncio
import json
import struct
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import laspy
import numpy as np
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.api.chat import pending_large_cloud_confirmation_from_history
from app.models.database import MessageModel
from app.services.agent_service import (
    AgentService,
    is_explicit_large_cloud_confirmation,
)
from app.services.llm_service import split_thinking_content
from app.services.mcp_service import (
    AUTO_SEGMENTATION_TOOL,
    PYCROWN_TOOL,
    SEGMENTANYTREE_TOOL,
    TREELEARN_TOOL,
    WATERSHED_TOOL,
    MCPService,
)
from tools.Segmentation.auto_segmentation import choose_segmentation_route


def _make_large_header_las(path: Path, fake_point_count: int = 105_000_000) -> Path:
    hdr = laspy.LasHeader(point_format=1, version="1.2")
    hdr.scales = np.array([0.001, 0.001, 0.001])
    hdr.offsets = np.array([500000.0, 4000000.0, 100.0])
    las = laspy.LasData(hdr)
    las.x = np.array([500000.0, 500050.0, 500025.0], dtype=np.float64)
    las.y = np.array([4000000.0, 4000050.0, 4000025.0], dtype=np.float64)
    las.z = np.array([100.0, 120.0, 110.0], dtype=np.float64)
    las.write(str(path))
    raw = bytearray(path.read_bytes())
    struct.pack_into("<I", raw, 107, fake_point_count)
    path.write_bytes(bytes(raw))
    return path


class _RecordingSession:
    def __init__(self, payload: dict):
        self.payload = payload
        self.calls: list[tuple[str, dict]] = []

    async def call_tool(self, name: str, args: dict):
        self.calls.append((name, dict(args)))
        return SimpleNamespace(
            isError=False,
            content=[SimpleNamespace(text=json.dumps(self.payload, ensure_ascii=False))],
        )


# --- P0-2: Thinking stripping & summary prompt fix ---

def test_split_thinking_content_handles_closed_and_template_opened_think():
    clean1, r1 = split_thinking_content("<think>内部推理过程</think>\n最终结论：共 21 棵树。")
    assert clean1 == "最终结论：共 21 棵树。"
    assert r1 == "内部推理过程"

    # DeepSeek-R1 chat template opens <think> in prompt and only emits </think> in output
    clean2, r2 = split_thinking_content("好的，我现在要分析结果...\n</think>\n平均树高 24.2 米。")
    assert clean2 == "平均树高 24.2 米。"
    assert "分析结果" in r2

    clean3, r3 = split_thinking_content("正常无思考标签回复。")
    assert clean3 == "正常无思考标签回复。"
    assert r3 == ""


def test_agent_summary_places_current_request_as_user_and_strips_thinking(monkeypatch):
    captured_messages = []

    async def fake_select_tool(**kwargs):
        return {"tool_name": "extract_tree_crown", "reason": "test", "arguments": {}}

    async def fake_call_tool(tool_name, query, file_context=None, arguments=None, **kwargs):
        return {
            "status": "success",
            "output_path": "crown.csv",
            "message": "已拟合 21 棵树的冠幅，平均冠幅 6.38 米。",
            "data": {"tree_count": 21, "crown_mean_m": 6.38},
        }

    async def fake_chat_complete(messages):
        captured_messages.extend(messages)
        return {"content": "嗯，先思考一下...\n</think>\n冠幅提取完成，共 21 棵树，平均 6.38 米。"}

    from app.services import agent_service as ag_mod

    monkeypatch.setattr(ag_mod.llm_service, "select_tool", fake_select_tool)
    monkeypatch.setattr(ag_mod.llm_service, "chat_complete", fake_chat_complete)
    monkeypatch.setattr(ag_mod.mcp_service, "call_tool", fake_call_tool)
    monkeypatch.setattr(ag_mod.mcp_service, "get_tool_catalog", lambda: [{"name": "extract_tree_crown"}])

    history = [
        {"role": "user", "content": "先做单木分割"},
        {"role": "assistant", "content": "<think>旧思考</think>分割完成"},
        {"role": "user", "content": "提取树高"},
        {"role": "assistant", "content": "树高提取完成"},
    ]
    res = asyncio.run(AgentService().process_message("继续提取冠幅", history=history))
    assert res["content"] == "冠幅提取完成，共 21 棵树，平均 6.38 米。"
    # Final message must be role=user containing the CURRENT request (not previous turn's)
    assert captured_messages[-1]["role"] == "user"
    assert "继续提取冠幅" in captured_messages[-1]["content"]
    assert "extract_tree_crown" in captured_messages[-1]["content"]
    # Previous assistant thinking should be stripped from compacted history
    assert all("<think>" not in m["content"] for m in captured_messages)


# --- P1-1: Cross-entry backend-enforced >100M large-cloud confirmation gate ---

@pytest.mark.parametrize(
    "tool_name",
    [
        AUTO_SEGMENTATION_TOOL,
        SEGMENTANYTREE_TOOL,
        TREELEARN_TOOL,
        PYCROWN_TOOL,
        WATERSHED_TOOL,
    ],
)
def test_mcp_service_blocks_unconfirmed_large_cloud_across_all_segmentation_tools(tmp_path: Path, tool_name: str):
    large_las = _make_large_header_las(tmp_path / "huge.las", 105_000_000)
    svc = MCPService()
    session = _RecordingSession({"status": "success", "output_path": "x.zip", "message": "ok", "data": {}})
    svc.all_tools[tool_name] = {"session": session, "description": "", "inputSchema": {}}
    fctx = [{"id": "f1", "filename": "huge.las", "file_type": "las", "file_path": str(large_las)}]

    # Even if caller passes allow_large_cloud=True in arguments, backend large_cloud_confirmed=False must block!
    res = asyncio.run(
        svc.call_tool(
            tool_name,
            "segment",
            file_context=fctx,
            arguments={"allow_large_cloud": True} if tool_name == AUTO_SEGMENTATION_TOOL else {},
            large_cloud_confirmed=False,
        )
    )
    assert res["status"] == "needs_confirmation"
    assert session.calls == []
    assert res["data"]["pending_confirmation"]["file_path"] == str(large_las.resolve())


def test_mcp_service_confirmed_large_cloud_injects_dedup_or_rejects_2d(tmp_path: Path):
    large_las = _make_large_header_las(tmp_path / "huge.las", 105_000_000)
    fctx = [{"id": "f1", "filename": "huge.las", "file_type": "las", "file_path": str(large_las)}]

    # Explicit SegmentAnyTree gets voxel_dedup_m=0.05 injected automatically
    svc = MCPService()
    sat_sess = _RecordingSession({"status": "success", "output_path": "sat.zip", "message": "ok", "data": {}})
    svc.all_tools[SEGMENTANYTREE_TOOL] = {"session": sat_sess, "description": "", "inputSchema": {}}
    res_sat = asyncio.run(
        svc.call_tool(SEGMENTANYTREE_TOOL, "confirm", file_context=fctx, arguments={}, large_cloud_confirmed=True)
    )
    assert res_sat["status"] == "success"
    assert len(sat_sess.calls) == 1
    assert sat_sess.calls[0][1]["voxel_dedup_m"] == pytest.approx(0.05)

    # Explicit Watershed is rejected cleanly even when confirmed (2D algorithm cannot voxel-dedup)
    ws_sess = _RecordingSession({"status": "success", "output_path": "ws.zip", "message": "ok", "data": {}})
    svc.all_tools[WATERSHED_TOOL] = {"session": ws_sess, "description": "", "inputSchema": {}}
    res_ws = asyncio.run(
        svc.call_tool(WATERSHED_TOOL, "confirm", file_context=fctx, arguments={}, large_cloud_confirmed=True)
    )
    assert res_ws["status"] == "error"
    assert "不支持超大点云体素去重" in res_ws["message"]
    assert ws_sess.calls == []


def test_agent_large_cloud_state_machine_blocks_hallucinated_confirm_and_file_switch(tmp_path: Path, monkeypatch):
    large_a = _make_large_header_las(tmp_path / "a.las", 105_000_000)
    large_b = _make_large_header_las(tmp_path / "b.las", 108_000_000)
    captured = []

    async def fake_select_tool(**kwargs):
        # Simulate LLM hallucinating allow_large_cloud=True even without prior pending confirmation
        return {"tool_name": AUTO_SEGMENTATION_TOOL, "reason": "test", "arguments": {"allow_large_cloud": True}}

    async def fake_call_tool(tool_name, query, file_context=None, arguments=None, *, large_cloud_confirmed=False):
        captured.append((tool_name, dict(arguments or {}), large_cloud_confirmed))
        return {"status": "needs_confirmation", "output_path": None, "message": "请确认", "data": {}}

    from app.services import agent_service as ag_mod

    monkeypatch.setattr(ag_mod.llm_service, "select_tool", fake_select_tool)
    monkeypatch.setattr(ag_mod.mcp_service, "call_tool", fake_call_tool)
    monkeypatch.setattr(ag_mod.mcp_service, "get_tool_catalog", lambda: [{"name": AUTO_SEGMENTATION_TOOL}])

    fctx_a = [{"id": "a", "filename": "a.las", "file_type": "las", "file_path": str(large_a)}]
    fctx_b = [{"id": "b", "filename": "b.las", "file_type": "las", "file_path": str(large_b)}]

    # 1. No pending confirmation -> backend overrides allow_large_cloud to False
    asyncio.run(AgentService().process_message("我确认使用 0.05 m 去重", history=[], file_context=fctx_a, pending_large_cloud_confirmation=None))
    assert captured[-1] == (AUTO_SEGMENTATION_TOOL, {"allow_large_cloud": False}, False)

    # 2. Pending confirmation for A, but user switches to B -> NOT confirmed!
    pending_a = {"file_path": str(large_a.resolve()), "point_count": 105_000_000}
    asyncio.run(AgentService().process_message("我确认使用 0.05 m 去重", history=[], file_context=fctx_b, pending_large_cloud_confirmation=pending_a))
    assert captured[-1] == (AUTO_SEGMENTATION_TOOL, {"allow_large_cloud": False}, False)

    # 3. Pending confirmation for A, user rejects -> NOT confirmed!
    asyncio.run(AgentService().process_message("算了，取消分割", history=[], file_context=fctx_a, pending_large_cloud_confirmation=pending_a))
    assert captured[-1] == (AUTO_SEGMENTATION_TOOL, {"allow_large_cloud": False}, False)

    # 4. Pending confirmation for A, same file A, user explicitly confirms -> CONFIRMED!
    asyncio.run(AgentService().process_message("我确认使用 0.05 m 体素去重继续执行", history=[], file_context=fctx_a, pending_large_cloud_confirmation=pending_a))
    assert captured[-1] == (AUTO_SEGMENTATION_TOOL, {"allow_large_cloud": True}, True)


def test_pending_large_cloud_confirmation_from_history_only_reads_latest_turn():
    now = datetime.now()
    pending_msg = MessageModel(
        id=1,
        session_id="s1",
        role="assistant",
        content="请确认",
        timestamp=now,
        tool_results=json.dumps([
            {
                "tool": AUTO_SEGMENTATION_TOOL,
                "result": {
                    "status": "needs_confirmation",
                    "data": {"pending_confirmation": {"file_path": "D:/huge.las", "point_count": 105_000_000}},
                },
            }
        ]),
    )
    normal_msg = MessageModel(
        id=2, session_id="s1", role="assistant", content="已取消", timestamp=now, tool_results=None
    )

    assert pending_large_cloud_confirmation_from_history([pending_msg])["file_path"] == "D:/huge.las"
    # Once another assistant turn occurs (e.g. user cancelled), pending confirmation expires
    assert pending_large_cloud_confirmation_from_history([pending_msg, normal_msg]) is None
    assert is_explicit_large_cloud_confirmation("我确认使用 0.05 m 去重") is True
    assert is_explicit_large_cloud_confirmation("不要去重了，取消", llm_allow_flag=True) is False


# --- P1-2: Auto recover_occluded_crowns forwarding ---

def test_auto_segmentation_accepts_and_forwards_recover_occluded_crowns(tmp_path: Path):
    dummy = tmp_path / "c.laz"
    dummy.write_bytes(b"x")
    svc = MCPService()
    fctx = [{"id": "c", "filename": "c.laz", "file_type": "laz", "file_path": str(dummy)}]

    parsed = svc.parse_auto_segmentation_args(fctx, {"preference": "fast", "recover_occluded_crowns": False})
    assert parsed["recover_occluded_crowns"] is False

    with pytest.raises(ValueError, match="recover_occluded_crowns"):
        svc.parse_auto_segmentation_args(fctx, {"recover_occluded_crowns": "false"})

    chm_route = choose_segmentation_route({"input_type": "chm_raster"}, preference="auto", recover_occluded_crowns=False)
    assert chm_route["selected_tool"] == "segment_trees_pycrown"
    assert chm_route["tool_kwargs"] == {"recover_occluded_crowns": False}

    fast_route = choose_segmentation_route(
        {"input_type": "point_cloud", "point_count": 1000, "bbox_density_pts_m2": 50.0},
        preference="fast",
        recover_occluded_crowns=False,
    )
    assert fast_route["selected_tool"] == "segment_trees_watershed"
    assert fast_route["tool_kwargs"] == {"recover_occluded_crowns": False}

    als_route = choose_segmentation_route(
        {"input_type": "point_cloud", "point_count": 1000, "bbox_density_pts_m2": 9.0},
        preference="auto",
        recover_occluded_crowns=False,
    )
    assert als_route["selected_tool"] == "segment_trees_pycrown"
    assert als_route["tool_kwargs"] == {"recover_occluded_crowns": False}


def test_restored_tools_output_to_results_dir_and_are_downloadable(tmp_path: Path, monkeypatch):
    from app.api.chat import downloadable_tool_result
    from app.core.config import settings

    monkeypatch.setattr(settings, "RESULTS_DIR", tmp_path)
    src = tmp_path / "in.las"
    src.write_bytes(b"las")
    fctx = [{"id": "f1", "filename": "in.las", "file_type": "las", "file_path": str(src)}]

    svc = MCPService()
    for tool in ("voxel_downsample", "statistical_filter", "extract_gap_fraction", "extract_lai"):
        args = svc.parse_tool_args(tool, "run", {}, fctx)
        assert Path(args["output_path"]).resolve().is_relative_to(tmp_path.resolve())
        assert args["file_path"] == str(src)

    conv_args = svc.parse_tool_args("convert_point_cloud_format", "convert", {}, fctx)
    assert conv_args["input_path"] == str(src)
    assert "file_path" not in conv_args
    assert Path(conv_args["output_path"]).resolve().is_relative_to(tmp_path.resolve())

    # Verify chat.py download whitelist accepts both preprocessing and forest structure outputs
    out_las = tmp_path / "job1" / "out_downsampled.las"
    out_las.parent.mkdir(parents=True, exist_ok=True)
    out_las.write_bytes(b"lasdata")
    msg_pre = MessageModel(
        id=10,
        session_id="s1",
        role="assistant",
        content="done",
        timestamp=datetime.now(),
        tool_results=json.dumps([{"tool": "voxel_downsample", "result": {"status": "success", "output_path": str(out_las)}}]),
    )
    dl_pre = downloadable_tool_result(msg_pre)
    assert dl_pre is not None and dl_pre[0] == out_las.resolve()

    out_csv = tmp_path / "job2" / "gap_fraction.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_csv.write_text("gap_fraction\n0.25\n", encoding="utf-8")
    msg_struct = MessageModel(
        id=11,
        session_id="s1",
        role="assistant",
        content="done",
        timestamp=datetime.now(),
        tool_results=json.dumps([{"tool": "extract_gap_fraction", "result": {"status": "success", "output_path": str(out_csv)}}]),
    )
    dl_struct = downloadable_tool_result(msg_struct)
    assert dl_struct is not None and dl_struct[0] == out_csv.resolve()

