"""Partition merged LAS records by complete global tree ID for the existing MCP tools."""

import csv
import math
from collections import Counter
from pathlib import Path

import laspy
import numpy as np

from tools.Segmentation.point_instances import TREE_INSTANCE_DIMENSION

CHUNK_POINTS = 250_000


def spool_parameter_batches(cloud: Path, scratch: Path, point_limit: int):
    with cloud.with_name("tree_summary.csv").open(newline="", encoding="utf-8-sig") as stream:
        trees = sorted((int(row["tree_id"]), int(row["point_count"])) for row in csv.DictReader(stream))
    if not trees or point_limit < 1:
        raise ValueError("分批参数提取需要有效树号和正数点数上限。")
    group_by_tree = np.full(len(trees) + 1, -1, dtype=np.int32)
    groups = []
    group_count = 0
    for i, (tree, point_count) in enumerate(trees, 1):
        if tree != i or point_count < 1:
            raise ValueError("合并点云的树号或点数汇总不完整。")
        if not groups or (group_count > 0 and group_count + point_count > point_limit):
            groups.append(scratch / f"batch_{len(groups):04d}.bin")
            group_count = 0
        group_by_tree[tree] = len(groups) - 1
        group_count += point_count

    actual = np.zeros(len(trees) + 1, dtype=np.int64)
    with laspy.open(cloud) as reader:
        header = reader.header.copy()
        for slab in reader.chunk_iterator(CHUNK_POINTS):
            ids = np.asarray(slab[TREE_INSTANCE_DIMENSION])
            if np.any((ids < 0) | (ids > len(trees))):
                raise ValueError("合并点云包含汇总表之外的树号。")
            actual += np.bincount(ids, minlength=len(actual))
            indices = np.flatnonzero(ids > 0)
            batches = group_by_tree[ids[indices]]
            order = np.argsort(batches, kind="stable")
            breaks = np.flatnonzero(np.diff(batches[order])) + 1
            for block in np.split(order, breaks):
                if not len(block):
                    continue
                with groups[batches[block[0]]].open("ab") as stream:
                    slab.array[indices[block]].tofile(stream)
    if not np.array_equal(actual[1:], [count for _, count in trees]):
        raise ValueError("合并点云实际树号点数与汇总表不一致。")
    return header, groups, len(trees)


def write_parameter_batch(spool, header):
    target = spool.with_suffix(".las")
    with spool.open("rb") as stream, laspy.open(target, mode="w", header=header) as writer:
        while len(records := np.fromfile(stream, dtype=header.point_format.dtype(), count=CHUNK_POINTS)):
            points = laspy.ScaleAwarePointRecord(records, header.point_format, header.scales, header.offsets)
            writer.write_points(points)
        if header.evlrs:
            writer.write_evlrs(header.evlrs)
    spool.unlink()
    return target


def combine_batch_tables(metric, table_results, output, source_trees, total_batches):
    rows, columns = {}, {}
    for path, _ in table_results:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            table = csv.DictReader(stream)
            columns.update(dict.fromkeys(table.fieldnames or []))
            for row in table:
                tree = int(row["treeid"])
                if tree in rows or not 1 <= tree <= source_trees:
                    raise ValueError("逐树参数表包含重复或未知树号。")
                rows[tree] = row
    if not columns:
        return {"status": "error", "output_path": None, "message": "各分批均未生成逐树参数表。",
                "data": {"batch_count": total_batches, "failed_batches": total_batches}}
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(columns))
        writer.writeheader()
        writer.writerows(rows[tree] for tree in sorted(rows))

    measured = len(rows)
    data = {"source_tree_count": source_trees, "batch_count": total_batches,
            "failed_batches": total_batches - len(table_results)}
    if metric == "dbh":
        statuses = Counter(row["measurement_status"] for row in rows.values())
        data["measurement_status_counts"] = dict(statuses)
        measured = statuses["measured"]
    data.update(tree_count=measured, unmeasured_tree_count=source_trees - measured)
    if metric == "height":
        data["tree_height_count"] = sum(1 for row in rows.values() if _finite(row.get("tree_height_m")))
    status = "success" if measured and len(table_results) == total_batches else "warning"
    message = f"完成 {len(table_results)}/{total_batches} 批，获得 {measured} 棵树的参数。"
    return {"status": status, "output_path": str(output), "message": message, "data": data}


def _finite(field):
    try:
        return math.isfinite(float(field))
    except (ValueError, TypeError):
        return False
