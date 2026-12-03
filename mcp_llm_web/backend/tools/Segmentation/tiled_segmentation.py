"""Run bounded XY tiles and restore instance predictions to original LAS point records."""

import asyncio
from contextlib import contextmanager
import csv
from itertools import chain
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import laspy
import numpy as np

from .point_instances import HEIGHT_DIMENSION, TREE_INSTANCE_DIMENSION
from .spatial_inputs import require_metric_crs


CHUNK_POINTS = 250_000


@contextmanager
def _exclusive_cache(cache):
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / "lock").open("a+b") as handle:
        try:
            import msvcrt
        except ImportError:
            import fcntl

            def lock():
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:
            def lock():
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            lock()
        except OSError as exc:
            raise RuntimeError("相同分块任务仍在运行，请稍后重试。") from exc
        yield


def _spool(source, scratch, width):
    tiles = {}
    offset = 0
    with laspy.open(source) as reader:
        header = reader.header
        require_metric_crs(header.parse_crs(), "待分块点云")
        if header.point_count == 0:
            raise ValueError("待分块点云为空。")
        dimensions = set(header.point_format.dimension_names)
        dimensions_by_lower = {name.lower(): name for name in dimensions}
        if TREE_INSTANCE_DIMENSION in dimensions_by_lower:
            raise ValueError("分块单木分割需要未分割的源点云。")
        existing_height = dimensions_by_lower.get(HEIGHT_DIMENSION)
        if existing_height is not None and header.point_format.dimension_by_name(existing_height).dtype != np.float64:
            raise ValueError("已有 lidaragent_hag 必须是 float64 米制离地高度。")
        dtype = np.dtype([("row", "<i8"), ("point", header.point_format.dtype())])
        origin = header.mins[:2].copy()
        for points in reader.chunk_iterator(CHUNK_POINTS):
            if "wavepacket_index" in dimensions and np.any(points.wavepacket_index):
                raise ValueError("分块入口暂不支持含波形数据包引用的 LAS。")
            xy = np.column_stack((points.x, points.y)) - origin
            cells = np.floor(xy / width).astype(np.int64)
            ordered = np.lexsort((cells[:, 1], cells[:, 0]))
            breaks = np.flatnonzero(np.any(np.diff(cells[ordered], axis=0), axis=1)) + 1
            for indexes in np.split(ordered, breaks):
                key = tuple(int(value) for value in cells[indexes[0]])
                spool, count = tiles.get(key, (scratch / f"core_{key[0]}_{key[1]}.bin", 0))
                records = np.empty(len(indexes), dtype=dtype)
                records["row"] = offset + indexes
                records["point"] = points.array[indexes]
                with spool.open("ab") as stream:
                    records.tofile(stream)
                tiles[key] = (spool, count + len(indexes))
            offset += len(points)
        if offset != header.point_count:
            raise ValueError("LAS 实际点数与文件头不一致。")
    return header, origin, dtype, tiles


def _neighbors(key, tiles, reach=1):
    for dx in range(-reach, reach + 1):
        for dy in range(-reach, reach + 1):
            other = key[0] + dx, key[1] + dy
            if other != key and other in tiles:
                yield other


def _halo_batches(key, grid, width, overlap):
    header, origin, dtype, tiles = grid
    lower = origin + np.asarray(key) * width - overlap
    upper = origin + (np.asarray(key) + 1) * width + overlap
    for other in _neighbors(key, tiles):
        with tiles[other][0].open("rb") as stream:
            while len(records := np.fromfile(stream, dtype=dtype, count=CHUNK_POINTS)):
                xy = np.column_stack((records["point"]["X"], records["point"]["Y"]))
                xy = xy * header.scales[:2] + header.offsets[:2]
                yield records[np.all((xy >= lower) & (xy < upper), axis=1)]


def _fits(grid, width, overlap, limit):
    tiles = grid[3]
    return all(core_count + sum(len(records) for records in _halo_batches(key, grid, width, overlap)) <= limit
               for key, (_, core_count) in tiles.items())


def _write_tile(tile, rows, key, grid, width, overlap):
    header, _, dtype, tiles = grid
    with (laspy.open(tile, "w", header=header, do_compress=False) as writer,
          rows.open("wb") as row_stream, tiles[key][0].open("rb") as core):
        for records in chain(_read_batches(core, dtype), _halo_batches(key, grid, width, overlap)):
            if len(records):
                points = laspy.ScaleAwarePointRecord(
                    records["point"].copy(), header.point_format, header.scales, header.offsets,
                )
                writer.write_points(points)
                records["row"].tofile(row_stream)
        if header.evlrs:
            writer.write_evlrs(header.evlrs)


def _read_batches(stream, dtype):
    while len(records := np.fromfile(stream, dtype=dtype, count=CHUNK_POINTS)):
        yield records


def _save_checkpoint(tile, prediction, rows, checkpoint):
    row_numbers = np.fromfile(rows, dtype="<i8")
    labels = np.empty(len(row_numbers), dtype=np.int32)
    heights = np.empty(len(row_numbers), dtype=np.float64)
    with laspy.open(tile) as original, laspy.open(prediction) as result:
        if (
            result.header.point_count != len(row_numbers)
            or not np.array_equal(original.header.scales, result.header.scales)
            or not np.array_equal(original.header.offsets, result.header.offsets)
        ):
            raise ValueError("分块产物未保留点数、坐标比例或偏移。")
        original_dims = {name.lower(): name for name in original.header.point_format.dimension_names}
        result_dims = {name.lower(): name for name in result.header.point_format.dimension_names}
        original_height = original_dims.get(HEIGHT_DIMENSION)
        result_tree = result_dims.get(TREE_INSTANCE_DIMENSION, TREE_INSTANCE_DIMENSION)
        result_height = result_dims.get(HEIGHT_DIMENSION, HEIGHT_DIMENSION)
        offset = 0
        for source, segmented in zip(
            original.chunk_iterator(CHUNK_POINTS), result.chunk_iterator(CHUNK_POINTS), strict=True
        ):
            if any(not np.array_equal(source[axis], segmented[axis]) for axis in ("X", "Y", "Z")):
                raise ValueError("分块产物点序或 XYZ 发生变化。")
            ids = np.asarray(segmented[result_tree])
            hag = np.asarray(segmented[result_height])
            if ids.dtype != np.int32 or hag.dtype != np.float64 or np.any(ids < 0):
                raise ValueError("分块产物的树号或离地高度不符合 LAS 契约。")
            if original_height is not None:
                hag = np.asarray(source[original_height])
            end = offset + len(source)
            labels[offset:end] = np.where((np.asarray(source.classification) == 2) | ~np.isfinite(hag), 0, ids)
            heights[offset:end] = hag
            offset = end
        if offset != len(row_numbers):
            raise ValueError("分块产物实际点数不完整。")
    temporary = checkpoint.with_name(f".{uuid4().hex}.npz")
    try:
        np.savez(temporary, rows=row_numbers, labels=labels, heights=heights)
        temporary.replace(checkpoint)
    finally:
        temporary.unlink(missing_ok=True)


def _overlap_matches(first, second):
    _, left, right = np.intersect1d(first["rows"], second["rows"], assume_unique=True, return_indices=True)
    a, b = first["labels"][left], second["labels"][right]
    aids, ac = np.unique(a, return_counts=True)
    bids, bc = np.unique(b, return_counts=True)
    counts_a, counts_b = dict(zip(aids, ac)), dict(zip(bids, bc))
    valid = (a > 0) & (b > 0)
    pairs, counts = np.unique(np.column_stack((a[valid], b[valid])), axis=0, return_counts=True)
    by_left, by_right = {}, {}
    for (aid, bid), votes in zip(pairs, counts):
        score = votes / (counts_a[aid] + counts_b[bid] - votes)
        if votes >= 3 and score >= 0.5:
            by_left.setdefault(aid, []).append((score, bid))
            by_right.setdefault(bid, []).append((score, aid))

    def unique_best(candidates):
        ordered = sorted(candidates, reverse=True)
        return ordered[0][1] if len(ordered) == 1 or ordered[0][0] > ordered[1][0] else None

    for aid, candidates in by_left.items():
        bid = unique_best(candidates)
        if bid is not None and unique_best(by_right[bid]) == aid:
            yield int(aid), int(bid)


def _link_instances(tiles, checkpoints, reach):
    parents, member_tiles = {}, {}

    def root(node):
        current = node
        while current in parents:
            current = parents[current]
        if current != node:
            parents[node] = current
        return current

    links = 0
    for left in sorted(tiles):
        with np.load(checkpoints[left]) as first:
            first_data = {name: first[name] for name in ("rows", "labels")}
        for right in _neighbors(left, tiles, reach):
            if right <= left:
                continue
            with np.load(checkpoints[right]) as second:
                second_data = {name: second[name] for name in ("rows", "labels")}
            for a, b in _overlap_matches(first_data, second_data):
                one, two = root((left, a)), root((right, b))
                group_a = member_tiles.get(one, {one[0]})
                group_b = member_tiles.get(two, {two[0]})
                if one != two and group_a.isdisjoint(group_b):
                    keep, replace = sorted((one, two))
                    parents[replace] = keep
                    member_tiles[keep] = group_a | group_b
                    member_tiles.pop(replace, None)
                    links += 1
    return root, links


def _merge(source, output, scratch, grid, checkpoints, width, overlap):
    header, _, _, tiles = grid
    root, links = _link_instances(tiles, checkpoints, math.ceil(2 * overlap / width))
    merged = np.memmap(scratch / "merged.dat", mode="w+", shape=(header.point_count,),
                       dtype=np.dtype([("id", "<i4"), ("hag", "<f8")]))
    try:
        global_ids = {}
        for key, (_, core_count) in sorted(tiles.items()):
            with np.load(checkpoints[key]) as data:
                rows = data["rows"][:core_count]
                ids, reverse = np.unique(data["labels"][:core_count], return_inverse=True)
                mapping = [global_ids.setdefault(root((key, int(tree))), len(global_ids) + 1) if tree else 0
                           for tree in ids]
                merged["id"][rows] = np.asarray(mapping, dtype=np.int32)[reverse]
                merged["hag"][rows] = data["heights"][:core_count]
        cloud = output / "tree_instances.las"
        summary = output / "tree_summary.csv"
        _export(source, cloud, summary, merged, len(global_ids))
        return {"cloud": cloud, "summary": summary, "tree_count": len(global_ids), "linked_pairs": links}
    finally:
        # Close the Windows mapping before TemporaryDirectory removes its files.
        del merged


def _export(source, cloud, summary, merged, tree_count):
    counts = np.zeros(tree_count + 1, dtype=np.int64)
    breast_counts = np.zeros_like(counts)
    highs = np.full(tree_count + 1, -np.inf)
    output_header = None
    offset = 0
    with laspy.open(source) as reader:
        output_header = reader.header.copy()
        output_header.add_extra_dim(laspy.ExtraBytesParams(name=TREE_INSTANCE_DIMENSION, type=np.int32))
        has_height = any(name.lower() == HEIGHT_DIMENSION for name in output_header.point_format.dimension_names)
        if not has_height:
            output_header.add_extra_dim(laspy.ExtraBytesParams(name=HEIGHT_DIMENSION, type=np.float64))
        with laspy.open(cloud, "w", header=output_header, do_compress=False) as target:
            for points in reader.chunk_iterator(CHUNK_POINTS):
                end = offset + len(points)
                ids, hag = merged["id"][offset:end], merged["hag"][offset:end]
                out = laspy.ScaleAwarePointRecord.zeros(len(points), header=output_header)
                for field in points.array.dtype.names:
                    out.array[field] = points.array[field]
                out[TREE_INSTANCE_DIMENSION] = ids
                if not has_height:
                    out[HEIGHT_DIMENSION] = hag
                target.write_points(out)
                positive = ids > 0
                np.add.at(counts, ids[positive], 1)
                np.maximum.at(highs, ids[positive], hag[positive])
                np.add.at(breast_counts, ids[positive & (hag >= 1.2) & (hag <= 1.4)], 1)
                offset = end
            if output_header.evlrs:
                target.write_evlrs(output_header.evlrs)
    with summary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("tree_id", "point_count", "height_m", "breast_height_points"))
        for tree in range(1, tree_count + 1):
            writer.writerow((tree, counts[tree], highs[tree], breast_counts[tree]))


async def _run_layout(source, cache, output, scratch, grid, segment, width, overlap):
    tiles = grid[3]
    checkpoints = {}
    reused = 0
    for key in sorted(tiles):
        checkpoint = cache / f"tile_{key[0]}_{key[1]}.npz"
        checkpoints[key] = checkpoint
        if checkpoint.is_file():
            reused += 1
            continue
        with TemporaryDirectory(dir=scratch) as tile_staging:
            tile_dir = Path(tile_staging)
            tile = tile_dir / f"tile_{key[0]}_{key[1]}.las"
            rows = tile_dir / "rows.bin"
            await asyncio.to_thread(_write_tile, tile, rows, key, grid, width, overlap)
            prediction = await segment(tile, tile_dir)
            await asyncio.to_thread(_save_checkpoint, tile, prediction, rows, checkpoint)
    output.mkdir(parents=True, exist_ok=True)
    merged = await asyncio.to_thread(_merge, source, output, scratch, grid, checkpoints, width, overlap)
    return {**merged, "tile_count": len(tiles), "reused_tiles": reused, "tile_width_m": width}


async def run_tiled_segmentation(source, cache, output, segment, *, tile_width, overlap, max_points):
    """Size buffered tiles before dispatch and reuse validated predictions on retry."""
    if not (math.isfinite(tile_width) and 0 < overlap < tile_width and max_points > 0):
        raise ValueError("分块需要有限的正数宽度、缓冲区和单块点数上限，且缓冲区小于宽度。")
    width = float(tile_width)
    minimum = min(width, overlap * 1.1)
    with _exclusive_cache(cache):
        while True:
            with TemporaryDirectory(dir=cache) as staging:
                scratch = Path(staging)
                grid = await asyncio.to_thread(_spool, source, scratch, width)
                if await asyncio.to_thread(_fits, grid, width, overlap, max_points):
                    layout_cache = cache if width == tile_width else cache / f"width_{width.hex()}"
                    layout_cache.mkdir(exist_ok=True)
                    return await _run_layout(source, layout_cache, output, scratch, grid, segment, width, overlap)
            if width == minimum:
                raise ValueError(f"缩小分块后仍有缓冲区超过 {max_points:,} 点。请调整缓冲区或单块点数上限。")
            width = max(minimum, width * 0.7)
