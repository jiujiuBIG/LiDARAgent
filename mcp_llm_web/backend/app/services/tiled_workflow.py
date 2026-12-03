import asyncio
import hashlib
import json
import math
import re
from pathlib import Path
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from laspy.errors import LaspyException
from app.core.config import settings
from app.services.forest_artifacts import instance_cloud
from app.services.mcp_service import AUTO_SEGMENTATION_TOOL, SEGMENTANYTREE_TOOL
from tools.Segmentation.auto_segmentation import LARGE_CLOUD_CONFIRM_POINTS, choose_segmentation_route, inspect_input_file
from tools.Segmentation.tiled_segmentation import run_tiled_segmentation


def tiled_intent(query):
    if re.search(r"(?:不(?:要|用)?|取消|禁止)\s*(?:自动)?(?:分块|切块)|整场直接|全场直接|0\.05\s*m?\s*体素去重", query, re.I):
        return False
    return bool(re.search(r"分块|切块|\btiled?\b", query, re.I))


def _archive_result(output, merged, metadata):
    archive = output / "tiled_segmentation.zip"
    temporary = output / f".{uuid4().hex}.zip"
    try:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED, allowZip64=True) as target:
            target.write(merged["cloud"], merged["cloud"].name)
            target.write(merged["summary"], merged["summary"].name)
            target.writestr("run.json", json.dumps(metadata, ensure_ascii=False, indent=2))
        temporary.replace(archive)
    finally:
        temporary.unlink(missing_ok=True)
    return archive


async def maybe_run_tiled(service, tool_name, query, args, *, confirmed, force_tiling, skip_archive=False):
    raw_source = args.get("point_cloud_path") or args.get("file_path")
    if not raw_source:
        return None
    source = Path(raw_source).resolve()
    explicit = force_tiling or tiled_intent(query)
    if source.suffix.lower() not in (".las", ".laz"):
        if explicit:
            raise ValueError("分块单木分割需要一份 LAS/LAZ 源点云。")
        return None
    try:
        profile = inspect_input_file(source)
    except (LaspyException, OSError, ValueError):
        if explicit:
            raise ValueError("无法读取所选 LAS/LAZ 点云。") from None
        return None
    count = profile["point_count"]
    large = count > LARGE_CLOUD_CONFIRM_POINTS
    # Preserve the separate, explicit approval for the existing whole-cloud voxel mode.
    whole_requested = bool(re.search(r"不(?:要|用)?分块|不(?:要|用)?切块|整场直接|全场直接|体素去重", query))
    if not explicit and (whole_requested or (confirmed and large) or count <= settings.TILED_SEGMENTATION_TRIGGER_POINTS):
        return None
    if args.get("point_cloud_path"):
        raise ValueError("分块模式需要单独选择 LAS/LAZ 点云，由各分块生成地形和冠层信息。")
    if large and not (confirmed and force_tiling):
        reason = f"点云包含 {count:,} 点。请回复「确认分块」后继续。"
        return {
            "status": "needs_confirmation", "output_path": None, "message": reason,
            "data": {"profile": profile, "pending_confirmation": {
                "file_path": str(source), "point_count": count, "requested_tool": tool_name,
                "processing_mode": "tiled",
            }},
        }

    tile_args = {name: value for name, value in args.items() if name not in {"file_path", "output_path"}}
    engine = tool_name
    if tool_name == AUTO_SEGMENTATION_TOOL:
        # Route once from the whole layout. Every tile uses the same engine and settings.
        route = choose_segmentation_route(
            {**profile, "point_count": min(count, LARGE_CLOUD_CONFIRM_POINTS)},
            preference=args["preference"], include_small_trees=args["include_small_trees"],
            recover_occluded_crowns=args["recover_occluded_crowns"],
        )
        engine, tile_args = route["selected_tool"], route["tool_kwargs"]
    if engine not in service.all_tools:
        raise ValueError(f"分块算法 {engine} 未加载。")

    limit = min(settings.TILED_SEGMENTATION_MAX_POINTS, 2**24) if engine == SEGMENTANYTREE_TOOL else settings.TILED_SEGMENTATION_MAX_POINTS
    overlap = settings.TILED_SEGMENTATION_OVERLAP_M
    density = max(profile["bbox_density_pts_m2"], 0.01)
    width = min(settings.TILED_SEGMENTATION_WIDTH_M, max(overlap + 1, math.sqrt(limit * 0.8 / density) - 2 * overlap))
    source_info = source.stat()
    config = {"engine": engine, "engine_arguments": tile_args, "tile_width_m": width,
              "overlap_m": overlap, "max_points_per_tile": limit, "mode": "tiled"}
    identity = [1, str(source), source_info.st_size, source_info.st_mtime_ns, config]
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cache = settings.CACHE_DIR / "tiled_segmentation" / key
    output = Path(args["output_path"])

    async def segment(path, directory):
        result_dir = directory / "segmentation"
        result = await service._invoke_registered_tool(
            engine, {**tile_args, "file_path": str(path), "output_path": str(result_dir)}
        )
        if result.get("status") != "success":
            raise RuntimeError(f"{path.stem} 分割失败：{result.get('message', '工具未返回有效产物')}")
        archive = Path(result.get("output_path") or "").resolve()
        cloud = instance_cloud(engine, archive, result.get("data") or {}) if archive.is_relative_to(result_dir) else None
        if cloud is None:
            raise RuntimeError(f"{path.stem} 未返回可复用的单木 LAS。")
        return cloud

    try:
        merged = await run_tiled_segmentation(source, cache, output, segment, tile_width=width, overlap=overlap, max_points=limit)
        metadata = {**config, **{name: merged[name] for name in
                                 ("tile_width_m", "tile_count", "reused_tiles", "tree_count", "linked_pairs")},
                    "point_count": count}
        if skip_archive:
            await asyncio.to_thread(
                (output / "run.json").write_text,
                json.dumps(metadata, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            archive = merged["cloud"]
        else:
            archive = await asyncio.to_thread(_archive_result, output, merged, metadata)
    except (LaspyException, ValueError) as exc:
        return {"status": "error", "output_path": None, "message": str(exc), "data": {"tiled": config}}
    except (RuntimeError, OSError) as exc:
        return {
            "status": "error", "output_path": None,
            "message": f"{exc} 已完成的分块将保留。请在同一会话回复「重试分块」。",
            "data": {"tiled": config, "pending_confirmation": {
                "file_path": str(source), "point_count": count, "requested_tool": tool_name,
                "processing_mode": "tiled", "action": "retry", "approved": confirmed and force_tiling,
            }},
        }
    return {
        "status": "success", "output_path": str(archive),
        "message": f"完成 {metadata['tile_count']} 块分析，合并得到 {metadata['tree_count']} 棵单木。",
        "data": {
            "tiled": metadata,
            "point_instance_export": {"filename": merged["cloud"].name},
            "segmented_cloud": str(merged["cloud"]),
            "routing": {"selected_tool": engine},
        },
    }
