from pathlib import Path

from app.services.mcp_service import (
    AUTO_SEGMENTATION_TOOL, DEEP_SEGMENTATION_TOOLS, PYCROWN_TOOL, WATERSHED_TOOL,
)


def sibling_result_file(output_path: Path, filename: str) -> Path | None:
    candidate = output_path.with_name(filename)
    try:
        if candidate.resolve(strict=True) == candidate and candidate.is_file():
            return candidate
    except (OSError, RuntimeError, ValueError):
        pass
    return None


def instance_cloud(tool: str, archive: Path, data: dict) -> Path | None:
    if tool == AUTO_SEGMENTATION_TOOL:
        routing = data.get("routing")
        tool = routing.get("selected_tool") if isinstance(routing, dict) else None
    if not isinstance(tool, str):
        return None
    if tool in DEEP_SEGMENTATION_TOOLS:
        exported = data.get("segmented_cloud")
        if isinstance(exported, str) and Path(exported).suffix.lower() in (".las", ".laz"):
            return sibling_result_file(archive, Path(exported).name)
    elif tool in (WATERSHED_TOOL, PYCROWN_TOOL) and data.get("point_instance_export", True) is not None:
        return sibling_result_file(archive, "tree_instances.las")
    return None
