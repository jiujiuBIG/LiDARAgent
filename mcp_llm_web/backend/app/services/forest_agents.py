import asyncio
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import laspy
import numpy as np

from app.core.config import settings
from app.services.forest_artifacts import instance_cloud, sibling_result_file
from app.services.forest_parameter_batches import combine_batch_tables, spool_parameter_batches, write_parameter_batch
from app.services.mcp_service import (
    ATTRIBUTE_EXTRACTION_TOOL, AUTO_SEGMENTATION_TOOL, LEWOS_TOOL, PYCROWN_TOOL, QSM_TOOL,
    WATERSHED_TOOL, mcp_service,
)
from tools.Segmentation.auto_segmentation import LARGE_CLOUD_CONFIRM_POINTS
from tools.Segmentation.lewos_classification import MAX_POINTS as LEWOS_MAX_POINTS
from tools.Segmentation.point_instances import HEIGHT_ABOVE_GROUND_FIELDS, TREE_INSTANCE_DIMENSION


METRICS = {
    "height": ("extract_tree_height", "tree_height.csv", "树高"),
    "crown": ("extract_tree_crown", "tree_crown.csv", "冠幅"),
    "dbh": ("extract_forest_dbh", "tree_dbh.csv", "胸径"),
}
RASTER_ENGINES = (PYCROWN_TOOL, WATERSHED_TOOL)


def result_file(result, suffix):
    path = Path(result.get("output_path") or "").resolve()
    if path.suffix.lower() == suffix and path.is_relative_to(settings.RESULTS_DIR.resolve()) and path.is_file():
        return path
    return None


@dataclass
class ForestInput:
    engine: str
    files: list[dict]
    point_count: int
    height_field: str | None
    reused_chm: bool
    reused_inputs: dict[str, str | int]


def _validate_chm(path, cloud_header):
    import rasterio
    from pyproj import CRS

    cloud_crs = cloud_header.parse_crs()
    with rasterio.open(path) as raster:
        if cloud_crs is None or raster.crs is None or not CRS.from_user_input(raster.crs).equals(
            cloud_crs, ignore_axis_order=True
        ):
            raise ValueError("CHM 与点云必须采用相同的已知坐标系。")
        left, bottom, right, top = raster.bounds
        minx, miny, _ = cloud_header.mins
        maxx, maxy, _ = cloud_header.maxs
        dx, dy = raster.res
        if left > minx + dx or bottom > miny + dy or right < maxx - dx or top < maxy - dy:
            raise ValueError("所选 CHM 的范围未覆盖点云。请提供已配准且覆盖该样地的 CHM。")


class PreprocessingAgent:
    def prepare(self, files, engine, engines):
        inputs = mcp_service.select_segmentation_inputs(files)
        source = inputs.get("point_cloud")
        if source is None:
            raise ValueError("请上传或选择一份 LAS/LAZ 点云完成逐树分析。")
        if engine == AUTO_SEGMENTATION_TOOL and "chm" in inputs:
            engine = next((tool for tool in RASTER_ENGINES if tool in engines), engine)
        reuse_chm = "chm" in inputs and engine in RASTER_ENGINES
        accepted = set(inputs.values()) if reuse_chm else {source}
        selected = [file for file in files if str(Path(file.get("file_path") or "")) in accepted]
        try:
            with laspy.open(source) as reader:
                header = reader.header
                if header.point_count <= 0:
                    raise ValueError("所选点云为空。")
                dimensions = {name.lower(): name for name in header.point_format.dimension_names}
                height_field = next((dimensions[key] for key in HEIGHT_ABOVE_GROUND_FIELDS if key in dimensions), None)
                reused_inputs = {}
                sample_limit = 250_000
                if header.point_count > LARGE_CLOUD_CONFIRM_POINTS:
                    reused_inputs["sampled_points"] = 0
                else:
                    sample = reader.read_points(min(header.point_count, sample_limit))
                    if header.point_count > sample_limit:
                        reused_inputs["sampled_points"] = len(sample)
                    if np.any(np.asarray(sample.classification) == 2):
                        reused_inputs["ground_classification"] = 2
                    if height_field and np.isfinite(np.asarray(sample[height_field])).any():
                        reused_inputs["hag_field"] = height_field
                if reuse_chm:
                    _validate_chm(inputs["chm"], header)
                    reused_inputs["chm"] = inputs["chm"]
                return ForestInput(engine, selected, header.point_count, height_field, reuse_chm, reused_inputs)
        except laspy.errors.LaspyException as exc:
            raise ValueError("无法读取所选 LAS/LAZ 的文件头。") from exc


@dataclass
class SegmentationOutput:
    result: dict
    archive: Path | None
    cloud: Path | None


class SegmentationAgent:
    async def run(self, prepared, query, dispatch, arguments):
        result = await dispatch(prepared.engine, query, prepared.files, arguments, skip_tiled_archive=True)
        archive = result_file(result, ".zip") if result.get("status") == "success" else None
        if archive is not None:
            cloud = instance_cloud(prepared.engine, archive, result.get("data") or {})
        elif result.get("status") == "success":
            cloud = result_file(result, ".las") or result_file(result, ".laz")
        else:
            cloud = None
        return SegmentationOutput(result, archive, cloud)


@dataclass
class ParameterOutput:
    entries: list[dict]
    tables: dict[str, Path]
    statuses: dict[str, str]


class StructuralModelingAgent:
    async def run(self, cloud: Path, query: str, structure: str, arguments: dict) -> ParameterOutput:
        output = ParameterOutput([], {}, {})

        async def call(tool, path, params):
            files = [{"filename": path.name, "file_path": str(path)}]
            result = await mcp_service.call_tool(tool, query, files, arguments=params)
            output.entries.append({"tool": tool, "arguments": params, "result": result})
            output.statuses[tool] = result.get("status", "error")
            return result

        def fail(tool, message):
            output.statuses[tool] = "error"
            output.entries.append({"tool": tool, "arguments": {}, "result": {"status": "error", "message": message}})

        try:
            with laspy.open(cloud) as reader:
                point_count = reader.header.point_count
                tree_field = next((name for name in reader.header.point_format.dimension_names
                                   if name.lower() == TREE_INSTANCE_DIMENSION), None)
        except (OSError, laspy.errors.LaspyException):
            fail(LEWOS_TOOL, "无法读取分割结果 LAS/LAZ。")
            return output
        if tree_field is None:
            fail(LEWOS_TOOL, "分割结果缺少树号字段，无法对指定单木进行枝叶分类。")
            return output

        tree_ids = arguments.get("tree_ids")
        if point_count > LEWOS_MAX_POINTS:
            if not tree_ids:
                fail(LEWOS_TOOL, "点云超过 LeWoS 输入上限，请指定需要处理的树号。")
                return output
            extraction = await call(ATTRIBUTE_EXTRACTION_TOOL, cloud, {"attribute": tree_field, "values": tree_ids})
            cloud = result_file(extraction, ".las") or result_file(extraction, ".laz")
            if extraction.get("status") != "success" or cloud is None:
                if extraction.get("status") == "success":
                    fail(LEWOS_TOOL, "选树工具未返回可用 LAS/LAZ。")
                return output

        common = {key: arguments[key] for key in ("tree_ids", "coordinate_unit") if key in arguments}
        lewos_args = {**common, **({"ft_threshold": arguments["ft_threshold"]} if "ft_threshold" in arguments else {})}
        leaf = await call(LEWOS_TOOL, cloud, lewos_args)
        if leaf.get("status") != "success":
            return output
        leaf_zip = result_file(leaf, ".zip")
        if leaf_zip is None:
            fail(LEWOS_TOOL, "LeWoS 未返回可用的成果包。")
            return output
        output.tables["leaf_wood.zip"] = leaf_zip

        if structure == "qsm":
            labeled = sibling_result_file(leaf_zip, "leaf_wood.las")
            if labeled is None:
                fail(QSM_TOOL, "LeWoS 成果缺少可用于建模的枝叶分类 LAS。")
                return output
            modeled = await call(QSM_TOOL, labeled, common)
            if modeled.get("status") == "success":
                model_zip = result_file(modeled, ".zip")
                if model_zip is not None:
                    output.tables["qsm_results.zip"] = model_zip
                else:
                    fail(QSM_TOOL, "QSM 未返回可用的成果包。")
        return output


def _cleanup_batch_tables(paths: list[Path], protected_parent: Path) -> None:
    results_root = settings.RESULTS_DIR.resolve()
    protected = protected_parent.resolve()
    for path in paths:
        try:
            resolved = path.resolve()
            if not resolved.is_relative_to(results_root):
                continue
            resolved.unlink(missing_ok=True)
            parent = resolved.parent
            if parent != results_root and parent != protected and parent.is_dir():
                try:
                    parent.rmdir()
                except OSError:
                    pass
        except OSError:
            pass


class ForestParameterAgent:
    async def run(self, cloud, query, metrics, *, tiled_point_count=0):
        point_count = tiled_point_count
        if point_count <= settings.FOREST_PARAMETER_BATCH_POINTS and cloud.with_name("tree_summary.csv").is_file():
            try:
                with laspy.open(cloud) as reader:
                    point_count = max(point_count, reader.header.point_count)
            except (OSError, laspy.errors.LaspyException):
                pass
        if point_count > settings.FOREST_PARAMETER_BATCH_POINTS:
            return await self._run_batched(cloud, query, metrics)
        return await self._run_single(cloud, query, metrics)

    async def _run_single(self, cloud, query, metrics):
        source = {"id": "segmented", "file_path": str(cloud), "filename": cloud.name,
                  "forest_input_kind": "tree_instances"}
        result = ParameterOutput([], {}, {})
        for metric in metrics:
            tool, filename, label = METRICS[metric]
            outcome = await mcp_service.call_tool(tool, query, [source])
            result.entries.append({"tool": tool, "arguments": {}, "result": outcome})
            status = outcome.get("status", "error")
            table = result_file(outcome, ".csv") if status in ("success", "warning") else None
            if table:
                result.tables[filename] = table
            result.statuses[label] = status if table else "error"
        return result

    async def _run_batched(self, cloud, query, metrics):
        result = ParameterOutput([], {}, {})
        tables = {metric: [] for metric in metrics}
        batch_files: list[Path] = []
        try:
            try:
                with TemporaryDirectory(dir=settings.CACHE_DIR, prefix="forest_parameters_") as scratch:
                    header, groups, source_trees = await asyncio.to_thread(
                        spool_parameter_batches, cloud, Path(scratch), settings.FOREST_PARAMETER_BATCH_POINTS
                    )
                    for group in groups:
                        batch = await asyncio.to_thread(write_parameter_batch, group, header)
                        current = await self._run_single(batch, query, metrics)
                        batch.unlink(missing_ok=True)
                        for metric, (_, filename, label) in ((key, METRICS[key]) for key in metrics):
                            if filename in current.tables:
                                tables[metric].append((current.tables[filename], current.statuses[label]))
                                batch_files.append(current.tables[filename])
            except (ValueError, OSError, laspy.errors.LaspyException) as exc:
                for metric in metrics:
                    tool, _, label = METRICS[metric]
                    result.entries.append({"tool": tool, "arguments": {}, "result": {
                        "status": "error", "output_path": None, "message": str(exc),
                    }})
                    result.statuses[label] = "error"
                return result
            output = cloud.parent / f"forest_parameters_{uuid4().hex}"
            output.mkdir()
            for metric in metrics:
                tool, filename, label = METRICS[metric]
                outcome = await asyncio.to_thread(
                    combine_batch_tables, metric, tables[metric], output / filename, source_trees, len(groups)
                )
                result.entries.append({"tool": tool, "arguments": {}, "result": outcome})
                result.statuses[label] = outcome["status"]
                if outcome["output_path"]:
                    result.tables[filename] = Path(outcome["output_path"])
            return result
        finally:
            _cleanup_batch_tables(batch_files, cloud.parent)
