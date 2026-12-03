"""Screen woody single-tree point clouds and archive headless PyTLidar QSM results."""

from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from uuid import uuid4

import laspy
import numpy as np
from mcp.server.fastmcp import FastMCP
from scipy.spatial import cKDTree

if __package__:
    from .point_instances import TREE_INSTANCE_DIMENSION, WOOD_LEAF_DIMENSION, WOOD_LEAF_WOOD
    from .qsm_worker import CYLINDER_FIELDS
else:
    from point_instances import TREE_INSTANCE_DIMENSION, WOOD_LEAF_DIMENSION, WOOD_LEAF_WOOD
    from qsm_worker import CYLINDER_FIELDS


mcp = FastMCP('TreeQSM')
MIN_WOOD_POINTS = 10_000
MAX_WOOD_POINTS = 1_000_000
MAX_INPUT_POINTS = 10_000_000
MIN_STEM_POINTS = 30
MAX_MEDIAN_SPACING = 0.02
MAX_P90_SPACING = 0.05
COLUMN_NAMES = (
    'tree_id', 'cylinder_id', 'parent_id', 'extension_id', 'branch_id', 'branch_order',
    'position_in_branch', 'start_x', 'start_y', 'start_z', 'axis_x', 'axis_y', 'axis_z',
    'length_m', 'radius_m', 'volume_m3', 'surface_coverage', 'fit_mad_m',
)
SUMMARY_NAMES = (
    'tree_id', 'wood_point_count', 'tree_height_m', 'dbh_m', 'cylinder_count', 'branch_count',
    'max_branch_order', 'total_volume_m3', 'trunk_volume_m3', 'branch_volume_m3', 'status', 'mesh',
)


def _check_input(header, coordinate_unit):
    if coordinate_unit not in (None, 'm'):
        raise ValueError('coordinate_unit 只接受米制 m。')
    crs = header.parse_crs()
    if crs is None:
        if coordinate_unit != 'm':
            raise ValueError('LAS/LAZ 缺少 CRS。请确认局部 XYZ 已使用米制并设置 coordinate_unit="m"。')
        unit_source = 'coordinate_unit'
    else:
        if not (crs.is_projected or crs.is_engineering) or len(crs.axis_info) < 2 or any(
            not math.isclose(axis.unit_conversion_factor or 0, 1) for axis in crs.axis_info
        ):
            raise ValueError('点云 CRS 必须为米制投影坐标系。请先重投影或使用真实米制局部坐标。')
        unit_source = crs.to_string()
    if not header.point_count:
        raise ValueError('LAS/LAZ 无点。')
    if header.point_count > MAX_INPUT_POINTS:
        raise ValueError(f'输入超过 {MAX_INPUT_POINTS} 点，请先按树号裁剪点云。')
    return unit_source


def _select_trees(las, tree_ids, wood_only):
    dimensions = {name.lower(): name for name in las.point_format.dimension_names}
    if tree_ids is not None and (
        not tree_ids or any(type(number) is not int or number < 1 for number in tree_ids)
        or len(set(tree_ids)) != len(tree_ids)
    ):
        raise ValueError('tree_ids 必须为互异正整数。')
    instance_field = dimensions.get(TREE_INSTANCE_DIMENSION)
    instance_ids = np.asarray(las[instance_field]) if instance_field is not None else None
    if instance_ids is None:
        if tree_ids is not None and len(tree_ids) != 1:
            raise ValueError('输入没有 lidaragent_tree_id，每次只能提供一个单木 tree_id。')
        tree_ids = tree_ids or [1]
    elif tree_ids is None:
        raise ValueError('实例点云必须显式提供 tree_ids。')
    elif instance_ids.shape != (len(las.points),) or instance_ids.dtype != np.int32:
        raise ValueError('lidaragent_tree_id 必须为 int32 单值维度。')
    else:
        missing = [tree_id for tree_id in tree_ids if not np.any(instance_ids == tree_id)]
        if missing:
            raise ValueError(f'点云中没有指定 tree_ids {missing}。')

    if WOOD_LEAF_DIMENSION in dimensions:
        labels = np.asarray(las[dimensions[WOOD_LEAF_DIMENSION]])
        if labels.shape != (len(las.points),) or labels.dtype != np.uint8:
            raise ValueError('lidaragent_wood_leaf 必须为 uint8 单值维度。')
        if np.any(labels > 2):
            raise ValueError('lidaragent_wood_leaf 只接受 0、1、2 标签。')
        wood_mask = labels == WOOD_LEAF_WOOD
        wood_source = WOOD_LEAF_DIMENSION
    elif wood_only:
        wood_mask = np.ones(len(las.points), dtype=bool)
        wood_source = 'wood_only'
    else:
        raise ValueError('请先执行 LeWoS 木质分离。经确认的纯木质单木可设置 wood_only=true。')
    return tree_ids, instance_ids, wood_mask, wood_source


def _tree_points(las, wood_mask, instance_ids, tree_id):
    mask = wood_mask if instance_ids is None else wood_mask & (instance_ids == tree_id)
    selected_count = int(np.count_nonzero(mask))
    if not selected_count:
        raise ValueError(f'树号 {tree_id} 无木质点。')
    if selected_count > MAX_WOOD_POINTS:
        raise ValueError(f'树号 {tree_id} 木质点超过 {MAX_WOOD_POINTS}，请先保留结构地降采样。')

    dimensions = ('X', 'Y', 'Z')
    xyz = np.column_stack([np.asarray(las[axis])[mask] for axis in dimensions])
    xyz = xyz * las.header.scales + las.header.offsets
    if not np.isfinite(xyz).all():
        raise ValueError(f'树号 {tree_id} 坐标包含非有限值。')
    _, unique_indices = np.unique(xyz, axis=0, return_index=True)
    xyz = xyz[np.sort(unique_indices)]
    if len(xyz) < MIN_WOOD_POINTS:
        raise ValueError(f'树号 {tree_id} 的去重木质点数 {len(xyz)} 少于 {MIN_WOOD_POINTS}。')

    origin = np.min(xyz, axis=0)
    points = xyz - origin
    z = points[:, 2]
    height = float(z.max())
    if min(np.ptp(points, axis=0)) <= 0 or height < 0.5:
        raise ValueError(f'树号 {tree_id} 的坐标范围退化，或树高跨度不足 0.5 米。')
    low_stem = int(np.count_nonzero((z > 0.02 * height) & (z < min(4., 0.1 * height))))
    if low_stem < MIN_STEM_POINTS:
        raise ValueError(f'树号 {tree_id} 的低干区只有 {low_stem} 个木质点，需要至少 {MIN_STEM_POINTS} 个。')
    breast_height = int(np.count_nonzero((z >= 1.25) & (z <= 1.35)))
    nn_dist = cKDTree(points).query(points, k=2)[0][:, 1]
    median, p90 = (float(value) for value in np.quantile(nn_dist, [0.5, 0.9]))
    if median > MAX_MEDIAN_SPACING or p90 > MAX_P90_SPACING:
        raise ValueError(
            f'树号 {tree_id} 木质点过稀，最近邻 q50={median:.4f} m、q90={p90:.4f} m，'
            f'需要 q50≤{MAX_MEDIAN_SPACING} m、q90≤{MAX_P90_SPACING} m。'
        )
    return points, origin, {
        'selected_wood_point_count': selected_count, 'wood_point_count': len(points),
        'input_height_span_m': height, 'low_stem_point_count': low_stem, 'breast_height_point_count': breast_height,
        'nn_p50_m': median, 'nn_p90_m': p90,
    }


def _fit_tree(points, directory):
    directory.mkdir()
    np.save(directory / 'points.npy', points, allow_pickle=False)
    configured_python = os.environ.get('LIDARAGENT_QSM_PYTHON')
    python = configured_python or sys.executable
    if configured_python:
        python_path = Path(configured_python).expanduser().resolve()
        if not python_path.is_file():
            raise ValueError('LIDARAGENT_QSM_PYTHON 必须指向独立 PyTLidar 环境的 Python 可执行文件。')
        python = str(python_path)
    worker = Path(__file__).with_name('qsm_worker.py').resolve()
    env = dict(os.environ, MPLBACKEND='Agg', PYTHONUTF8='1')
    env.setdefault('OMP_NUM_THREADS', '1')
    env.setdefault('OPENBLAS_NUM_THREADS', '1')
    log = directory / 'worker.log'
    try:
        with log.open('wb') as stream:
            completed = subprocess.run([python, str(worker), str(directory)], cwd=directory, env=env, stdout=stream,
                                       stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=1800, check=False)
    except subprocess.TimeoutExpired as exc:
        raise ValueError('PyTLidar 建模超过 1800 秒。请先对木质单木保留结构地降采样。') from exc
    if completed.returncode:
        with log.open('rb') as stream:
            stream.seek(max(log.stat().st_size - 2500, 0))
            details = stream.read().decode('utf-8', errors='replace').strip()
        raise RuntimeError(f'PyTLidar 建模失败。请检查 LIDARAGENT_QSM_PYTHON 及输入：{details}')
    with np.load(directory / 'cylinders.npz', allow_pickle=False) as arrays:
        cylinders = {name: arrays[name] for name in CYLINDER_FIELDS}
    return cylinders, json.loads((directory / 'engine.json').read_text(encoding='utf-8'))


def _validate_geometry(cylinders):
    count = len(cylinders['radius'])
    for name in CYLINDER_FIELDS:
        expected = (count, 3) if name in ('start', 'axis') else (count,)
        if cylinders[name].shape != expected:
            raise ValueError(f'QSM 圆柱字段 {name} 形状无效。')
    if count < 2 or any(not np.isfinite(cylinders[field]).all() for field in ('start', 'axis', 'radius', 'length')):
        raise ValueError('QSM 圆柱模型缺少有效几何。')
    if np.any(cylinders['radius'] <= 0) or np.any(cylinders['length'] <= 0):
        raise ValueError('QSM 圆柱半径和长度必须为正值。')
    if not np.allclose(np.linalg.norm(cylinders['axis'], axis=1), 1., atol=1e-5):
        raise ValueError('QSM 圆柱轴向必须为单位向量。')

    parents = cylinders['parent']
    extension = cylinders['extension']
    numeric_ids = ('parent', 'extension', 'branch', 'BranchOrder', 'PositionInBranch')
    if any(not np.issubdtype(cylinders[field].dtype, np.integer) for field in numeric_ids):
        raise ValueError('QSM 圆柱拓扑索引必须为整数。')
    if (np.count_nonzero(parents == -1) != 1 or np.any(parents < -1) or np.any(parents >= count)
            or np.any(extension < 0) or np.any(extension >= count) or np.any(cylinders['branch'] < 0)
            or np.any(cylinders['BranchOrder'] < 0) or np.any(cylinders['PositionInBranch'] < 0)
            or not np.any(cylinders['branch'] == 0)):
        raise ValueError('QSM 圆柱拓扑越界或根节点无效。')
    visited = np.zeros(count, dtype=bool)
    for index in range(count):
        path = set()
        while index != -1 and not visited[index]:
            if index in path:
                raise ValueError('QSM 圆柱拓扑包含循环父链。')
            path.add(index)
            index = parents[index]
        visited[list(path)] = True


def _write_ply(path, tree_id, starts, axes, lengths, radii):
    sides = 12
    theta = np.arange(sides) * (2 * np.pi / sides)
    anchors = np.eye(3)[np.argmin(np.abs(axes), axis=1)]
    tangent = np.cross(axes, anchors)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    bitangent = np.cross(axes, tangent)
    offsets = radii[:, None, None] * (np.cos(theta)[None, :, None] * tangent[:, None, :]
                                     + np.sin(theta)[None, :, None] * bitangent[:, None, :])
    ends = starts + axes * lengths[:, None]
    circles = np.concatenate((starts[:, None] + offsets, ends[:, None] + offsets,
                              starts[:, None], ends[:, None]), axis=1)
    with path.open('w', encoding='ascii', newline='\n') as stream:
        stream.write(f'ply\nformat ascii 1.0\ncomment tree_id {tree_id}\n'
                     f'element vertex {len(starts) * (2 * sides + 2)}\n'
                     'property double x\nproperty double y\nproperty double z\n'
                     f'element face {len(starts) * sides * 4}\n'
                     'property list uchar int vertex_indices\nend_header\n')
        np.savetxt(stream, circles.reshape(-1, 3), fmt='%.12g')
        for cylinder in range(len(starts)):
            base = cylinder * (2 * sides + 2)
            for side in range(sides):
                a, b = base + side, base + (side + 1) % sides
                c, d = a + sides, b + sides
                stream.write(f'3 {a} {b} {c}\n3 {b} {d} {c}\n'
                             f'3 {base + 2 * sides} {b} {a}\n3 {base + 2 * sides + 1} {c} {d}\n')


def _export_tree(directory, writer, tree_id, origin, stats, cylinders, engine):
    _validate_geometry(cylinders)
    lengths, radii = cylinders['length'].astype(float), cylinders['radius'].astype(float)
    starts = cylinders['start'] + origin
    axes = cylinders['axis']
    ends = starts + axes * lengths[:, None]
    branches = cylinders['branch']
    volumes = np.pi * radii**2 * lengths
    height = float(max(starts[:, 2].max(), ends[:, 2].max()) - min(starts[:, 2].min(), ends[:, 2].min()))
    if height <= 0 or not np.isfinite(volumes).all() or not np.isfinite(height):
        raise ValueError(f'树号 {tree_id} 的 QSM 高度或材积无效。')

    mesh = f'tree_{tree_id}.ply'
    _write_ply(directory / mesh, tree_id, starts, axes, lengths, radii)
    for index in range(len(lengths)):
        topology = [int(cylinders[key][index]) for key in ('parent', 'extension', 'branch', 'BranchOrder',
                                                           'PositionInBranch')]
        quality = [float(cylinders[key][index]) if np.isfinite(cylinders[key][index]) else ''
                   for key in ('SurfCov', 'mad')]
        writer.writerow([tree_id, index, *topology, *starts[index], *axes[index], lengths[index],
                         radii[index], volumes[index], *quality])
    dbh = engine['metrics'].get('DBHcyl')
    if stats['breast_height_point_count'] < MIN_STEM_POINTS or dbh is None or not dbh > 0:
        dbh = None
    return {
        'tree_id': tree_id, 'wood_point_count': stats['wood_point_count'], 'tree_height_m': height, 'dbh_m': dbh,
        'cylinder_count': len(lengths), 'branch_count': int(len(np.unique(branches)) - 1),
        'max_branch_order': int(cylinders['BranchOrder'].max()), 'total_volume_m3': float(volumes.sum()),
        'trunk_volume_m3': float(volumes[branches == 0].sum()),
        'branch_volume_m3': float(volumes[branches != 0].sum()), 'status': 'success', 'mesh': mesh,
    }


def _build(file_path, tree_ids, coordinate_unit, wood_only, output_path):
    source = Path(file_path).resolve()
    if source.suffix.lower() not in ('.las', '.laz') or not source.is_file():
        raise ValueError('请提供有效的 LAS 或 LAZ 点云文件。')
    if type(wood_only) is not bool:
        raise ValueError('wood_only 必须为布尔值。')
    with laspy.open(source) as reader:
        unit_source = _check_input(reader.header, coordinate_unit)
        las = reader.read()
    tree_ids, instance_ids, wood_mask, wood_source = _select_trees(las, tree_ids, wood_only)
    with source.open('rb') as stream:
        source_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    started = time.perf_counter()
    output = Path(output_path).resolve()
    output.mkdir(parents=True, exist_ok=True)
    run_id = f'qsm_{uuid4().hex}'
    with TemporaryDirectory(prefix='.qsm-', dir=output) as temporary:
        scratch = Path(temporary)
        files = scratch / 'artifacts'
        files.mkdir()
        trees = []
        with ((files / 'qsm_cylinders.csv').open('w', encoding='utf-8', newline='') as cylinder_file,
              (files / 'qsm_summary.csv').open('w', encoding='utf-8', newline='') as summary_file):
            cylinder_writer = csv.writer(cylinder_file)
            cylinder_writer.writerow(COLUMN_NAMES)
            summary_writer = csv.DictWriter(summary_file, fieldnames=SUMMARY_NAMES)
            summary_writer.writeheader()
            for tree_id in tree_ids:
                points, origin, stats = _tree_points(las, wood_mask, instance_ids, tree_id)
                cylinders, engine = _fit_tree(points, scratch / f'work_{tree_id}')
                summary = _export_tree(files, cylinder_writer, tree_id, origin, stats, cylinders, engine)
                summary_writer.writerow(summary)
                trees.append({**stats, **summary, 'wood_source': wood_source,
                              'local_model_offset_xyz_m': origin.tolist(), 'engine': engine})
        run = {'schema_version': 1, 'run_id': run_id, 'source_file': str(source), 'source_sha256': source_hash,
               'source_point_count': len(las.points), 'coordinate_unit': 'm', 'unit_basis': unit_source,
               'elapsed_seconds': time.perf_counter() - started, 'trees': trees}
        (files / 'run.json').write_text(json.dumps(run, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        result = scratch / 'qsm_results.zip'
        with zipfile.ZipFile(result, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            for artifact in sorted(files.iterdir()):
                archive.write(artifact, artifact.name)
        destination = output / run_id / result.name
        destination.parent.mkdir()
        os.replace(result, destination)
    return {'status': 'success', 'output_path': str(destination), 'message': f'QSM 完成，共 {len(trees)} 棵树。',
            'data': run}


@mcp.tool(name='build_tree_qsm')
async def build_tree_qsm(
    file_path: str,
    tree_ids: list[int] | None = None,
    coordinate_unit: Literal['m'] | None = None,
    wood_only: bool = False,
    output_path: str = './',
) -> dict:
    """Build QSM models from metre-scale LAS/LAZ of woody individual trees.

    Use wood_only for independently verified wood-only data. For LeWoS output the lidaragent_wood_leaf
    dimension is authoritative and only value 1 is modeled. Use tree_ids to select positive instance IDs
    or identify a single tree with no instance dimension. Confirm coordinate_unit='m' for local scans without CRS.
    """
    try:
        return await asyncio.to_thread(_build, file_path, tree_ids, coordinate_unit, wood_only, output_path)
    except Exception as exc:
        return {'status': 'error', 'output_path': None, 'message': str(exc), 'data': None}


if __name__ == '__main__':
    mcp.run(transport='stdio')
