"""Run LeWoS per selected tree and attach one label to each input point."""

import asyncio
import csv
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import laspy
import numpy as np
from mcp.server.fastmcp import FastMCP

if not __package__:
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from tools.Segmentation.point_instances import (
    TREE_INSTANCE_DIMENSION,
    WOOD_LEAF_DIMENSION,
    WOOD_LEAF_LEAF,
    WOOD_LEAF_UNCLASSIFIED,
    WOOD_LEAF_WOOD,
)


mcp = FastMCP("LeWoSLeafWoodClassification")
MAX_POINTS = 1_000_000
MAX_TREES = 32
MIN_TREE_POINTS = 100
CLASSIFIED_LAS = "leaf_wood.las"
SUMMARY_FIELDS = (
    "tree_id", "total_points", "wood_points", "leaf_points", "unclassified_points",
    "wood_ratio", "leaf_ratio", "status",
)
WORKER = """
import sys
from lewos import lewos
import numpy as np

points = np.load(sys.argv[1], allow_pickle=False)
result = lewos(points, ft_threshold=float(sys.argv[3]), paral=0)
np.save(sys.argv[2], result, allow_pickle=False)
"""


def _predict_labels(points, threshold):
    executable = os.environ.get("LIDARAGENT_LEWOS_PYTHON")
    if not executable:
        try:
            from lewos import lewos
        except ImportError as exc:
            raise ValueError("LeWoS 环境不可用。请安装 LeWoS-py 或配置 LIDARAGENT_LEWOS_PYTHON。") from exc
        return lewos(points, ft_threshold=threshold, paral=0)

    with TemporaryDirectory(prefix="lidaragent-lewos-") as workspace:
        source = Path(workspace) / "xyz.npy"
        target = Path(workspace) / "labels.npy"
        np.save(source, points, allow_pickle=False)
        environment = {
            **os.environ,
            "OMP_NUM_THREADS": os.environ.get("LIDARAGENT_LEWOS_THREADS", "4"),
            "OPENBLAS_NUM_THREADS": "1",
        }
        environment.pop("PYTHONPATH", None)
        run = subprocess.run(
            [executable, "-c", WORKER, str(source), str(target), str(threshold)],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800,
            env=environment,
        )
        if run.returncode != 0 or not target.is_file():
            detail = (run.stderr or run.stdout).strip().splitlines()
            raise ValueError(f"LeWoS 独立进程失败：{detail[-1] if detail else run.returncode}")
        return np.load(target, allow_pickle=False)


def _read_cloud(file_path, coordinate_unit):
    source = Path(file_path)
    if source.suffix.lower() not in {".las", ".laz"} or not source.is_file():
        raise ValueError("请选择有效的 LAS 或 LAZ 点云。")
    with laspy.open(source) as reader:
        header = reader.header
        if header.point_count == 0:
            raise ValueError("输入点云为空。")
        if header.point_count > MAX_POINTS:
            raise ValueError(f"输入超过 {MAX_POINTS:,} 点上限，请先提取目标单木。")
        if header.point_format.id in (4, 5, 9, 10) or any(v.user_id.lower() == "copc" for v in header.vlrs):
            raise ValueError("请先转换带波形或 COPC 索引的点云为标准 LAS/LAZ。")
        if coordinate_unit not in {None, "m", "metre", "meter"}:
            raise ValueError("LeWoS 需要米制 XYZ。")
        crs = header.parse_crs()
        if crs is None and coordinate_unit is None:
            raise ValueError("点云缺少 CRS。已知为米制局部坐标时，请明确指定 coordinate_unit=m。")
        if crs is not None and (
            not (crs.is_projected or crs.is_engineering)
            or len(crs.axis_info) < 2
            or any(not math.isclose(axis.unit_conversion_factor or 0, 1.0) for axis in crs.axis_info)
        ):
            raise ValueError("LeWoS 需要米制笛卡尔 XYZ，检测到非米制或非笛卡尔 CRS。")
        return reader.read()


def _select_trees(cloud, tree_ids):
    fields = {name.lower(): name for name in cloud.point_format.dimension_names}
    if WOOD_LEAF_DIMENSION in fields:
        raise ValueError(f"输入已有 {WOOD_LEAF_DIMENSION}，请选择原始 LAS 重新分类。")
    if tree_ids is not None and (not tree_ids or any(tree_id <= 0 for tree_id in tree_ids)):
        raise ValueError("tree_ids 必须是非空的正树号列表。")
    instance_field = fields.get(TREE_INSTANCE_DIMENSION)
    if instance_field is None:
        if tree_ids is not None:
            raise ValueError(f"输入缺少 {TREE_INSTANCE_DIMENSION}，无法选择 tree_ids={tree_ids}。")
        return np.ones(len(cloud.points), dtype=np.int32), [1]

    instances = np.asarray(cloud[instance_field])
    if instances.dtype != np.int32 or instances.ndim != 1:
        raise ValueError(f"{TREE_INSTANCE_DIMENSION} 必须为 int32 单值字段。")
    available = {int(tree_id) for tree_id in np.unique(instances) if tree_id > 0}
    selected = sorted(set(tree_ids) if tree_ids is not None else available)
    missing = set(selected) - available
    if missing:
        raise ValueError(f"找不到指定树号：{sorted(missing)}。")
    if not selected:
        raise ValueError("输入没有已分配的正树号。")
    if len(selected) > MAX_TREES:
        raise ValueError(f"分类最多支持 {MAX_TREES} 棵树，请缩小 tree_ids 范围。")
    return instances, selected


def _write_results(cloud, labels, summary, output_path):
    output_dir = Path(output_path).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    published = output_dir / uuid4().hex
    with TemporaryDirectory(prefix="lewos-", dir=output_dir) as workspace:
        staging = Path(workspace) / "artifacts"
        staging.mkdir()
        las_path = staging / CLASSIFIED_LAS
        csv_path = staging / "leaf_wood_summary.csv"
        archive_path = staging / "leaf_wood.zip"
        cloud.add_extra_dim(laspy.ExtraBytesParams(name=WOOD_LEAF_DIMENSION, type=np.uint8))
        cloud[WOOD_LEAF_DIMENSION] = labels
        cloud.write(las_path)
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS)
            writer.writeheader()
            writer.writerows(summary)
        with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
            for path in (las_path, csv_path):
                archive.write(path, path.name)
        staging.rename(published)
    return published / archive_path.name


def _classify(file_path, output_path, ft_threshold, tree_ids, coordinate_unit):
    if not math.isfinite(ft_threshold) or not 0 < ft_threshold <= 1:
        raise ValueError("ft_threshold 必须大于 0 且不超过 1。")
    cloud = _read_cloud(file_path, coordinate_unit)
    instances, trees = _select_trees(cloud, tree_ids)
    xyz = cloud.xyz
    usable = (np.asarray(cloud.classification) != 2) & np.isfinite(xyz).all(axis=1)
    labels = np.full(len(xyz), WOOD_LEAF_UNCLASSIFIED, dtype=np.uint8)
    summary = []
    for tree_id in trees:
        tree = instances == tree_id
        selected = np.flatnonzero(tree & usable)
        total = int(tree.sum())
        wood = leaf = 0
        status = "insufficient_points"
        if len(selected) >= MIN_TREE_POINTS:
            raw = np.asarray(_predict_labels(xyz[selected], ft_threshold))
            if raw.shape != (len(selected),) or not np.isin(raw, (0, 1)).all():
                raise ValueError("LeWoS 返回的类别或点数与输入不一致。")
            labels[selected] = np.where(raw == 1, WOOD_LEAF_WOOD, WOOD_LEAF_LEAF)
            wood = int((raw == 1).sum())
            leaf = len(raw) - wood
            status = "success" if wood and leaf else "single_class"
        summary.append({
            "tree_id": tree_id, "total_points": total, "wood_points": wood, "leaf_points": leaf,
            "unclassified_points": total - wood - leaf, "wood_ratio": wood / total,
            "leaf_ratio": leaf / total, "status": status,
        })
    if not np.any(labels):
        raise ValueError(f"所选单木均少于 {MIN_TREE_POINTS} 个有效非地面点。")
    return _write_results(cloud, labels, summary, output_path), summary


@mcp.tool()
async def classify_leaf_wood_lewos(
    file_path: str,
    output_path: str = "./",
    ft_threshold: float = 0.125,
    tree_ids: list[int] | None = None,
    coordinate_unit: str | None = None,
) -> dict:
    """Classify a metric single-tree LAS/LAZ or specified tree IDs with LeWoS.

    Use coordinate_unit='m' when known local coordinates lack a CRS. Ground,
    invalid and unselected points receive 0, wood receives 1 and leaf 2. Review
    the classified wood before reusing it to fit a QSM.
    """
    try:
        archive, summary = await asyncio.to_thread(_classify, file_path, output_path, ft_threshold, tree_ids, coordinate_unit)
        return {
            "status": "success", "output_path": str(archive),
            "message": "LeWoS 枝叶分类完成。请检查木质候选点后再用于三维建模。",
            "data": {"trees": summary, "ft_threshold": ft_threshold, "label_dimension": WOOD_LEAF_DIMENSION},
        }
    except Exception as exc:
        return {"status": "error", "output_path": None, "message": f"LeWoS 分类失败：{exc}", "data": None}


if __name__ == "__main__":
    mcp.run(transport="stdio")
