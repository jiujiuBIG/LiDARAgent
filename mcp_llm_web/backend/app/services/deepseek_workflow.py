import asyncio
import json
from functools import lru_cache
from pathlib import Path
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from openai import APIError

from app.core.config import settings
from app.services.forest_agents import (
    METRICS, ForestParameterAgent, PreprocessingAgent, SegmentationAgent, StructuralModelingAgent,
)
from app.services.forest_artifacts import sibling_result_file
from app.services.llm_service import llm_service, split_thinking_content
from app.services.mcp_service import (
    AUTO_SEGMENTATION_TOOL, LEWOS_TOOL, PYCROWN_TOOL, QSM_TOOL, SEGMENTANYTREE_TOOL,
    SEGMENTATION_TOOLS, SINGLE_TREE_TOOLS, TREELEARN_TOOL, WATERSHED_TOOL, mcp_service,
)


FOREST_WORKFLOW_TOOL = "analyze_forest"
INSPECT_TOOL = "inspect_point_cloud"
LEGACY_ROUTER = "route_existing_tool"
TREE_PROPERTIES = {
    "tree_ids": {"type": "array", "items": {"type": "integer", "minimum": 1}},
    "coordinate_unit": {"type": "string", "enum": ["m"],
                        "description": "用户确认无 CRS 的局部坐标为米制时传入。"},
}
THRESHOLD_PROPERTY = {"type": "number", "exclusiveMinimum": 0, "maximum": 1}
SEGMENTATION_PARAMETERS = {
    **{name: {"type": "number"} for name in (
        "chm_resolution_m", "min_distance_m", "sigma_m", "min_canopy_height_m", "min_height_m", "crown_radius_m",
        "voxel_dedup_m",
    )},
    **{name: {"type": "boolean"} for name in (
        "use_pointcloud_supplement", "recover_occluded_crowns", "include_small_trees",
    )},
    "min_instance_points": {"type": "integer", "minimum": 0},
    "tau_min": {"type": "integer"},
    "weight_variant": {"type": "string", "enum": ["default", "small"]},
    "preference": {"type": "string", "enum": ["auto", "segmentanytree", "treelearn", "high_purity", "pycrown", "fast", "watershed"]},
}
RASTER_PARAMETERS = {
    "chm_resolution_m", "min_distance_m", "sigma_m", "min_canopy_height_m", "use_pointcloud_supplement",
    "recover_occluded_crowns",
}
DEEP_PARAMETERS = {"min_instance_points", "voxel_dedup_m"}
ENGINE_PARAMETERS = {
    AUTO_SEGMENTATION_TOOL: {"preference", "include_small_trees", "recover_occluded_crowns"},
    WATERSHED_TOOL: RASTER_PARAMETERS,
    PYCROWN_TOOL: RASTER_PARAMETERS | {"min_height_m", "crown_radius_m"},
    SEGMENTANYTREE_TOOL: DEEP_PARAMETERS,
    TREELEARN_TOOL: DEEP_PARAMETERS | {"weight_variant", "tau_min"},
}


@lru_cache(maxsize=1)
def _forest_workflow_skill():
    path = Path(__file__).resolve().parents[1] / "skills" / "forest-workflow" / "SKILL.md"
    return path.read_text(encoding="utf-8")


def function_tool(name, description, properties=None):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {}, "additionalProperties": False},
    }}


def _write_forest_archive(target: Path, cloud: Path, summary: Path, tables: dict[str, Path]) -> None:
    temporary = target.with_name(f".{uuid4().hex}.zip")
    try:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED, allowZip64=True) as output:
            output.write(cloud, cloud.name)
            if summary.is_file() and summary.resolve() == summary:
                output.write(summary, summary.name)
            for name, path in tables.items():
                output.write(path, name)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


async def analyze_forest(query, files, arguments, segment, engines):
    structure = arguments.get("structure")
    metrics = arguments.get("metrics", [] if structure else list(METRICS))
    default_engine = AUTO_SEGMENTATION_TOOL if AUTO_SEGMENTATION_TOOL in engines else next(iter(engines), None)
    engine = arguments.get("segmentation_tool", default_engine)
    if (
        not isinstance(engine, str) or engine not in engines
        or structure not in (None, "leaf_wood", "qsm")
        or not isinstance(metrics, list) or (not metrics and not structure)
        or any(not isinstance(metric, str) or metric not in METRICS for metric in metrics)
    ):
        return [], {"status": "error", "message": "所选分割方法或参数不可用。"}
    tree_ids = arguments.get("tree_ids")
    if structure and tree_ids is not None and (
        not isinstance(tree_ids, list) or not tree_ids or any(type(tree_id) is not int or tree_id <= 0 for tree_id in tree_ids)
        or len(set(tree_ids)) != len(tree_ids)
    ):
        return [], {"status": "error", "message": "tree_ids 必须是非空、互异的正树号列表。"}
    if structure == "qsm" and not tree_ids:
        return [], {"status": "error", "message": "从样地分割结果建立 QSM 时，请指定目标树号。"}
    metrics = list(dict.fromkeys(metrics))
    try:
        prepared = PreprocessingAgent().prepare(files, engine, engines)
    except (ValueError, OSError) as exc:
        return [], {"status": "error", "message": str(exc)}
    segment_args = {key: arguments[key] for key in SEGMENTATION_PARAMETERS if key in arguments}
    unsupported = sorted(segment_args.keys() - ENGINE_PARAMETERS.get(prepared.engine, set()))
    if unsupported:
        return [], {"status": "error", "message": f"{prepared.engine} 不支持参数：{', '.join(unsupported)}。请指定适用的分割方法。"}
    workflow = [{
        "agent": "preprocessing", "status": "success", "point_count": prepared.point_count,
        "available_hag": prepared.height_field, "reused": ["CHM"] if prepared.reused_chm else [],
        "reused_inputs": prepared.reused_inputs,
    }]

    segmented = await SegmentationAgent().run(prepared, query, segment, segment_args)
    result = segmented.result
    entries = [{"tool": prepared.engine, "arguments": segment_args, "result": result}]
    data = result.get("data") or {}
    route = data.get("routing") or {}
    workflow.append({"agent": "segmentation", "status": result.get("status", "error"),
                     "tool": route.get("selected_tool") or prepared.engine})
    if result.get("status") != "success":
        pending = data.get("pending_confirmation")
        if pending and pending.get("processing_mode") == "tiled":
            pending["forest_arguments"] = {**arguments, "segmentation_tool": prepared.engine, "metrics": metrics}
        return entries, result
    archive, cloud = segmented.archive, segmented.cloud
    if cloud is None:
        return entries, {"status": "error", "message": "分割未生成可用于续算的单木 LAS。"}

    files_to_package = {}
    stages = {}
    if metrics:
        parameters = await ForestParameterAgent().run(
            cloud, query, metrics, tiled_point_count=(data.get("tiled") or {}).get("point_count", 0)
        )
        entries.extend(parameters.entries)
        stages.update(parameters.statuses)
        files_to_package.update(parameters.tables)
        parameter_status = "success" if all(value == "success" for value in parameters.statuses.values()) else "warning"
        workflow.append({"agent": "parameters", "status": parameter_status, "metrics": parameters.statuses})
    if structure:
        modeled = await StructuralModelingAgent().run(cloud, query, structure, arguments)
        entries.extend(modeled.entries)
        stages.update(modeled.statuses)
        files_to_package.update(modeled.tables)
        model_status = "success" if all(value == "success" for value in modeled.statuses.values()) else "error"
        workflow.append({"agent": "structural_modeling", "status": model_status, "tools": modeled.statuses})
    anchor = archive or cloud
    target = anchor.with_name("forest_analysis.zip")
    summary = anchor.with_name("tree_summary.csv")
    await asyncio.to_thread(_write_forest_archive, target, cloud, summary, files_to_package)
    status = "success" if all(value == "success" for value in stages.values()) else "warning"
    labels = {"success": "已生成", "warning": "已生成，含测量提示", "error": "失败"}
    stage_names = {LEWOS_TOOL: "枝叶分类", QSM_TOOL: "QSM 建模"}
    message = "单木 LAS 已生成。" + "，".join(
        f"{stage_names.get(label, label)}{labels.get(value, '未完成')}" for label, value in stages.items()
    ) + "。"
    failed = [entry["result"].get("message") for entry in entries if entry["result"].get("status") == "error"]
    if any(failed):
        message += " ".join(dict.fromkeys(detail for detail in failed if detail))
    combined_data = {"stages": stages, "workflow": workflow}
    if data.get("tiled"):
        combined_data["tiled"] = data["tiled"]
        message = result["message"] + message
    combined = {"status": status, "output_path": str(target), "message": message, "data": combined_data}
    entries.insert(0, {"tool": FOREST_WORKFLOW_TOOL, "arguments": {}, "result": combined})
    return entries, combined


async def run_deepseek_workflow(query, history, files, segment):
    """Return None when the existing single-tool router should handle the request."""
    available = {tool["name"] for tool in mcp_service.get_tool_catalog()}
    engines = sorted(available & SEGMENTATION_TOOLS)
    tools = [function_tool(LEGACY_ROUTER, "将本次单项操作交给现有工具路由。")]
    if INSPECT_TOOL in available:
        tools.append(function_tool(INSPECT_TOOL, "读取已选 LAS/LAZ 的点数等基本信息。"))
    if LEWOS_TOOL in available:
        tools.append(function_tool(
            LEWOS_TOOL, "对选定单木或指定树号分类枝叶。若用户同时要求 QSM，先执行分类，再执行 QSM。",
            {**TREE_PROPERTIES, "ft_threshold": THRESHOLD_PROPERTY},
        ))
    if QSM_TOOL in available:
        tools.append(function_tool(
            QSM_TOOL, "对枝叶分类结果的木质点或用户确认的纯木质单木拟合 QSM。",
            {**TREE_PROPERTIES, "wood_only": {"type": "boolean", "description": "仅在用户确认输入为纯木质时设为真。"}},
        ))
    structures = (["leaf_wood", "qsm"] if QSM_TOOL in available else ["leaf_wood"]) if LEWOS_TOOL in available else []
    if engines and (structures or all(tool in available for tool, _, _ in METRICS.values())):
        workflow_properties = {
            "segmentation_tool": {"type": "string", "enum": engines},
            "metrics": {"type": "array", "items": {"type": "string", "enum": list(METRICS)}},
            **SEGMENTATION_PARAMETERS,
        }
        if structures:
            workflow_properties.update(TREE_PROPERTIES, ft_threshold=THRESHOLD_PROPERTY,
                                       structure={"type": "string", "enum": structures})
        tools.append(function_tool(
            FOREST_WORKFLOW_TOOL, "在同一请求中完成样地单木分割，再按需提取逐树参数或对指定树号分类、建模。",
            workflow_properties,
        ))
    allowed = {tool["function"]["name"] for tool in tools}
    attachments = [Path(str(file.get("filename") or "")).name for file in files]
    messages = [{
        "role": "system",
        "content": "你是 LiDARAgent 林业点云助手。\n" + _forest_workflow_skill(),
    }, *history, {"role": "user", "content": f"当前请求：{query}\n选择的文件：{json.dumps(attachments, ensure_ascii=False)}"}]
    entries = []
    outcomes = {}
    combined = None
    content = ""
    classified_files = None
    classified_arguments = {}
    for _ in range(5):
        try:
            turn = await llm_service.deepseek_tool_turn(messages, tools)
        except APIError:
            if not outcomes:
                raise
            break
        if not turn.tool_calls:
            content, _ = split_thinking_content(turn.content)
            break
        messages.append(turn.model_dump(include={"role", "content", "tool_calls"}))
        for call in turn.tool_calls:
            name = call.function.name
            if name == LEGACY_ROUTER and not outcomes:
                return None
            if name not in outcomes:
                try:
                    arguments = json.loads(call.function.arguments)
                except (TypeError, ValueError):
                    arguments = None
                if name not in allowed or not isinstance(arguments, dict) or name == LEGACY_ROUTER:
                    outcome = {"status": "error", "message": "工具或工具参数不可用。"}
                elif name == INSPECT_TOOL:
                    point_clouds = [file for file in files
                                    if Path(file.get("file_path") or "").suffix.lower() in (".las", ".laz")]
                    outcome = await mcp_service.call_tool(name, query, point_clouds, arguments={})
                    entries.append({"tool": name, "arguments": {}, "result": outcome})
                elif name in SINGLE_TREE_TOOLS:
                    inputs = files
                    if name == QSM_TOOL and LEWOS_TOOL in outcomes:
                        inputs = classified_files or []
                        arguments = {**classified_arguments, **arguments}
                    outcome = await mcp_service.call_tool(name, query, inputs, arguments=arguments)
                    if name == LEWOS_TOOL and outcome.get("status") == "success" and outcome.get("output_path"):
                        archive = Path(outcome["output_path"]).resolve()
                        if archive.is_relative_to(settings.RESULTS_DIR.resolve()) and archive.is_file():
                            cloud = sibling_result_file(archive, "leaf_wood.las")
                            if cloud is not None:
                                classified_files = [{"filename": cloud.name, "file_path": str(cloud),
                                                     "forest_input_kind": "leaf_wood"}]
                                classified_arguments = {
                                    key: arguments[key] for key in TREE_PROPERTIES if key in arguments
                                }
                    entries.insert(0, {"tool": name, "arguments": arguments, "result": outcome})
                    combined = outcome
                else:
                    steps, outcome = await analyze_forest(query, files, arguments, segment, engines)
                    entries = steps + entries
                    combined = outcome
                outcomes[name] = outcome
            outcome = outcomes[name]
            data = outcome.get("data") or {}
            public_data = {key: data[key] for key in ("point_count", "stages", "tree_count", "trees") if key in data}
            if data.get("tiled"):
                public_data["tile_count"] = data["tiled"].get("tile_count")
            messages.append({
                "role": "tool", "tool_call_id": call.id,
                "content": json.dumps({"status": outcome.get("status"), **public_data}, ensure_ascii=False),
            })
        if combined and combined.get("status") in ("error", "needs_confirmation"):
            break

    primary = combined or next(iter(outcomes.values()), {})
    if primary.get("status") in ("error", "needs_confirmation", "warning") or not content:
        content = primary.get("message") or "未能完成本次分析，请检查输入后重试。"
    return content, entries, primary
