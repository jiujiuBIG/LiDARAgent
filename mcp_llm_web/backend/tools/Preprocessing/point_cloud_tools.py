"""File-level inspection, grid statistics and attribute selection for LAS/LAZ."""

import json
import sys
from collections import Counter
from dataclasses import dataclass
from math import ceil, floor, isfinite, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from uuid import uuid4

import laspy
import numpy as np
import rasterio
from mcp.server.fastmcp import FastMCP
from rasterio.crs import CRS
from rasterio.transform import from_origin

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.Segmentation.spatial_inputs import require_metric_crs

mcp = FastMCP("PointCloudTools")
CHUNK_SIZE = 500_000
MAX_GRID_CELLS = 10_000_000
GridStatistic = Literal["count", "density", "z_min", "z_max", "z_mean", "z_range", "z_std"]
ReturnMode = Literal["first", "last", "single"]


def _input_path(file_path: str) -> Path:
    path = Path(file_path)
    if path.suffix.lower() not in (".las", ".laz"):
        raise ValueError("请选择 LAS 或 LAZ 点云。")
    return path


def _output_file(output_path: str, label: str, suffix: str) -> Path:
    folder = Path(output_path).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{label}_{uuid4().hex[:12]}{suffix}"


def _success(path: Path, message: str, data: dict) -> dict:
    return {"status": "success", "output_path": str(path), "message": message, "data": data}


def _error(exc: Exception) -> dict:
    return {"status": "error", "output_path": None, "message": str(exc), "data": None}


@dataclass
class _Summary:
    count: int = 0
    minimum: float = np.inf
    maximum: float = -np.inf
    mean: float = 0.0
    squared_deviations: float = 0.0

    def update(self, values) -> None:
        values = np.asarray(values, dtype=np.float64)
        values = values[np.isfinite(values)]
        if not len(values):
            return
        size = len(values)
        total = self.count + size
        mean = float(values.mean())
        delta = mean - self.mean
        deviations = values - mean
        self.squared_deviations += float(np.sum(deviations * deviations)) + delta**2 * (self.count * size / total)
        self.mean += delta * (size / total)
        self.count = total
        self.minimum = min(self.minimum, float(values.min()))
        self.maximum = max(self.maximum, float(values.max()))

    def data(self) -> dict | None:
        if not self.count:
            return None
        return {
            "count": self.count, "min": self.minimum, "max": self.maximum,
            "mean": self.mean, "std": sqrt(self.squared_deviations / self.count),
        }


@mcp.tool()
async def inspect_point_cloud(file_path: str, output_path: str = "./") -> dict:
    """Inspect one LAS/LAZ (点云概要 / 点数 / 分类分布 / 回波统计). Report XYZ bounds,
    Z/intensity/GPS time summaries, CRS, point format and fields as JSON."""
    try:
        source = _input_path(file_path)
        with laspy.open(source) as reader:
            header = reader.header
            crs = header.parse_crs()
            dimensions = list(header.point_format.dimension_names)
            metrics = {field: _Summary() for field in ("x", "y", "z", "intensity", "gps_time")}
            histogram_fields = ("classification", "return_number", "number_of_returns")
            histograms = {field: Counter() for field in histogram_fields}
            for points in reader.chunk_iterator(CHUNK_SIZE):
                for field, summary in metrics.items():
                    if field != "gps_time" or field in dimensions:
                        summary.update(points[field])
                for field, histogram in histograms.items():
                    counts = np.bincount(np.asarray(points[field], dtype=np.int64))
                    histogram.update({str(code): int(count) for code, count in enumerate(counts) if count})
            data = {
                "point_count": metrics["x"].count,
                "crs": crs.to_string() if crs else None,
                "las_version": str(header.version),
                "point_format": header.point_format.id,
                "dimensions": dimensions,
                "extra_dimensions": list(header.point_format.extra_dimension_names),
                "bounds": {axis: [metrics[axis].minimum, metrics[axis].maximum] if metrics[axis].count else None
                           for axis in "xyz"},
                **{field: metrics[field].data() for field in ("z", "intensity", "gps_time")},
                **{f"{field}_counts": dict(histogram) for field, histogram in histograms.items()},
            }
        payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
        target = _output_file(output_path, "info", ".json")
        with TemporaryDirectory(dir=target.parent) as work:
            temporary = Path(work) / "data.json"
            temporary.write_text(payload + "\n", encoding="utf-8")
            temporary.replace(target)
        return _success(target, f"已读取点云概要，共 {data['point_count']:,} 个点。", data)
    except Exception as exc:
        return _error(exc)


@mcp.tool()
async def grid_point_cloud_statistics(
    file_path: str, output_path: str = "./", resolution: float = 1.0,
    statistic: GridStatistic = "count", input_crs: str | None = None,
) -> dict:
    """Compute a GeoTIFF of point count, density or Z statistics (网格点数 / 点密度栅格 / 网格高程统计).
    Resolution is in metres. Use input_crs only for a known source CRS, never for reprojection."""
    try:
        source = _input_path(file_path)
        area = resolution * resolution
        if resolution <= 0 or not isfinite(area) or area == 0:
            raise ValueError("网格分辨率必须为有限的正数，且像元面积必须可表示。")
        with laspy.open(source) as reader:
            header = reader.header
            if not header.point_count:
                raise ValueError("点云没有可用于网格统计的点。")
            embedded = header.parse_crs()
            crs = require_metric_crs(embedded if embedded is not None else input_crs, f"点云 {source.name}")
            if embedded is not None and input_crs is not None and CRS.from_user_input(input_crs) != crs:
                raise ValueError("指定的 CRS 与点云文件中的 CRS 不一致。")
            xy_min = header.mins[:2]
            xy_max = header.maxs[:2]
            scale, offset = header.scales[:2], header.offsets[:2]
            if not np.isfinite([xy_min, xy_max, scale, offset]).all() or np.any(scale <= 0):
                raise ValueError("LAS/LAZ 的平面坐标范围或比例无效。")
            raw_min = np.rint((xy_min - offset) / scale).astype(np.int64)
            raw_max = np.rint((xy_max - offset) / scale).astype(np.int64)
            raw_origin = (raw_min[0], raw_max[1])
            spans = _cell_offsets(raw_max - raw_min, scale, resolution)
            if any(not isfinite(span) or span < 0 or span >= MAX_GRID_CELLS for span in spans):
                raise ValueError("点云范围无效或网格过大，请检查源范围或提高网格分辨率。")
            width, height = (floor(span) + 1 for span in spans)
            if height * width > MAX_GRID_CELLS:
                raise ValueError(f"网格超过 {MAX_GRID_CELLS:,} 个像元，请提高网格分辨率。")
            transform = from_origin(xy_min[0], xy_max[1], resolution, resolution)
            values, occupied, point_count = _aggregate_grid(reader, (height, width), raw_origin, resolution, statistic)

        target = _output_file(output_path, f"grid_{statistic}", ".tif")
        unit = "points/m²" if statistic == "density" else "points" if statistic == "count" else "source_z_unit"
        with TemporaryDirectory(dir=target.parent) as work:
            temporary = Path(work) / "data.tif"
            with rasterio.open(
                temporary, "w", driver="GTiff", height=height, width=width, count=1,
                dtype="float64", crs=crs, transform=transform, nodata=np.nan, compress="deflate",
            ) as dataset:
                dataset.set_band_description(1, statistic)
                dataset.set_band_unit(1, unit)
                dataset.write(values, 1)
            temporary.replace(target)
        return _success(target, f"已生成 {resolution:g} 米网格统计（{statistic}），有效像元 {occupied:,} 个。", {
            "statistic": statistic, "resolution": resolution, "unit": unit, "crs": crs.to_string(),
            "width": width, "height": height, "occupied_cells": occupied, "point_count": point_count,
        })
    except Exception as exc:
        return _error(exc)


def _cell_offsets(delta, scale, resolution):
    # Use integer LAS deltas before scaling to avoid cancellation at large projected coordinates.
    quotient = delta * scale / resolution
    return quotient + 4 * np.finfo(np.float64).eps * np.abs(quotient)


def _grid_indices(points, shape, origin, scale, resolution):
    height, width = shape
    rows = np.floor(_cell_offsets(origin[1] - points.Y.astype(np.int64), scale[1], resolution)).astype(np.int64)
    cols = np.floor(_cell_offsets(points.X.astype(np.int64) - origin[0], scale[0], resolution)).astype(np.int64)
    if (np.any(rows < 0) or np.any(rows >= height) or np.any(cols < 0) or np.any(cols >= width)):
        raise ValueError("点坐标超出 LAS/LAZ 文件头记录的网格范围。")
    return rows * width + cols


def _aggregate_grid(reader, shape, origin, resolution, statistic):
    height, width = shape
    size = height * width
    scale = reader.header.scales[:2]
    counts = np.zeros(size, dtype=np.int64)
    minimum = np.full(size, np.inf) if statistic in ("z_min", "z_range") else None
    maximum = np.full(size, -np.inf) if statistic in ("z_max", "z_range") else None
    sums = np.zeros(size) if statistic in ("z_mean", "z_std") else None
    for points in reader.chunk_iterator(CHUNK_SIZE):
        index = _grid_indices(points, shape, origin, scale, resolution)
        np.add.at(counts, index, 1)
        if statistic not in ("count", "density"):
            z = np.asarray(points.z)
            if minimum is not None:
                np.minimum.at(minimum, index, z)
            if maximum is not None:
                np.maximum.at(maximum, index, z)
            if sums is not None:
                np.add.at(sums, index, z)

    occupied = counts > 0
    if statistic in ("count", "density"):
        values = counts.astype(np.float64)
        if statistic == "density":
            values /= resolution * resolution
    elif statistic == "z_min":
        values = minimum
    elif statistic == "z_max":
        values = maximum
    elif statistic == "z_range":
        values = maximum - minimum
    else:
        np.divide(sums, counts, out=sums, where=occupied)
        values = sums
        if statistic == "z_std":
            values = np.zeros(size)
            reader.seek(0)
            for points in reader.chunk_iterator(CHUNK_SIZE):
                index = _grid_indices(points, shape, origin, scale, resolution)
                np.add.at(values, index, (np.asarray(points.z) - sums[index]) ** 2)
            np.divide(values, counts, out=values, where=occupied)
            np.sqrt(values, out=values)
    values[~occupied] = np.nan
    return values.reshape(height, width), int(occupied.sum()), int(counts.sum())


def _numeric_mask(field, values, minimum, maximum):
    if np.issubdtype(field.dtype, np.integer):
        limits = np.iinfo(field.dtype)
        if values is not None:
            valid = [value for value in values if limits.min <= value <= limits.max]
            return np.isin(field, np.asarray(valid, dtype=field.dtype))
        lower = limits.min if minimum is None else max(limits.min, ceil(minimum))
        upper = limits.max if maximum is None else min(limits.max, floor(maximum))
        if lower > upper:
            return np.zeros(field.shape, dtype=bool)
        return (field >= lower) & (field <= upper)
    if values is not None:
        return np.isin(field, values)
    mask = np.isfinite(field)
    if minimum is not None:
        mask &= field >= minimum
    if maximum is not None:
        mask &= field <= maximum
    return mask


@mcp.tool()
async def extract_point_cloud_by_attribute(
    file_path: str, attribute: str, output_path: str = "./", values: list[int] | None = None,
    minimum: int | float | None = None, maximum: int | float | None = None,
    return_mode: ReturnMode | None = None,
) -> dict:
    """Select LAS/LAZ points by attribute (按分类 / 高程 / 强度 / 回波 / GPS 时间 / 额外字段提取).
    Choose exactly one criterion: integer values, an inclusive minimum/maximum range,
    or return_mode for return_number. Use z for absolute elevation, and exact LAS names for extra fields."""
    try:
        source = _input_path(file_path)
        has_range = minimum is not None or maximum is not None
        if sum([values is not None, has_range, return_mode is not None]) != 1 or values == []:
            raise ValueError("请选择一种提取条件：非空值列表、数值范围或回波模式。")
        if any(bound is not None and not isfinite(bound) for bound in (minimum, maximum)):
            raise ValueError("提取范围必须是有限数值。")
        if minimum is not None and maximum is not None and minimum > maximum:
            raise ValueError("提取范围的下界不能大于上界。")
        if return_mode is not None and attribute != "return_number":
            raise ValueError("回波模式只能用于 return_number 字段。")

        target = _output_file(output_path, "extracted", source.suffix.lower())
        with laspy.open(source) as reader, TemporaryDirectory(dir=target.parent) as work:
            header = reader.header
            if header.point_format.id in (4, 5, 9, 10):
                raise ValueError("暂不支持带波形数据的 LAS 点格式属性提取。")
            if attribute not in set(header.point_format.dimension_names) | {"x", "y", "z"}:
                raise ValueError(f"点云没有可提取的字段 {attribute}。")
            dimension = attribute.upper() if attribute in ("x", "y", "z") else attribute
            if header.point_format.dimension_by_name(dimension).num_elements != 1:
                raise ValueError("请选择单值数值型 LAS 字段。")

            # COPC spatial indexes refer to the original point layout and are invalid for a subset.
            header.vlrs[:] = [vlr for vlr in header.vlrs if vlr.user_id.lower() != "copc"]
            evlrs = header.evlrs
            if evlrs is not None:
                evlrs[:] = [vlr for vlr in evlrs if vlr.user_id.lower() != "copc"]
            temporary = Path(work) / f"data{target.suffix}"
            selected = 0
            with laspy.open(temporary, mode="w", header=header) as writer:
                for points in reader.chunk_iterator(CHUNK_SIZE):
                    field = np.asarray(points[attribute])
                    if return_mode is not None:
                        total = np.asarray(points.number_of_returns)
                        mask = {
                            "first": (field == 1) & (total >= 1),
                            "last": (field == total) & (field >= 1),
                            "single": (field == 1) & (total == 1),
                        }[return_mode]
                    else:
                        mask = _numeric_mask(field, values, minimum, maximum)
                    if mask.any():
                        kept = points[mask]
                        writer.write_points(kept)
                        selected += len(kept)
                if evlrs:
                    writer.write_evlrs(evlrs)
            if not selected:
                raise ValueError("没有点匹配指定的属性条件。")
            temporary.replace(target)
        return _success(target, f"已按 {attribute} 提取 {selected:,} 个点。", {
            "attribute": attribute, "input_points": header.point_count, "selected_points": selected,
            "values": values, "minimum": minimum, "maximum": maximum, "return_mode": return_mode,
        })
    except Exception as exc:
        return _error(exc)


if __name__ == "__main__":
    mcp.run(transport="stdio")
