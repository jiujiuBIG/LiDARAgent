import asyncio
import csv
import importlib
import io
import json
import sys
import zipfile

import laspy
import numpy as np
import pytest
from pyproj import CRS


def cloud(tmp_path, labels=None, ids=None, crs=None, compressed=False, mixed_case=False,
          id_dtype=np.int32, label_dtype=np.uint8):
    header = laspy.LasHeader(point_format=3, version='1.4')
    if crs:
        header.add_crs(CRS.from_epsg(crs))
    header.scales = [0.00001] * 3
    las = laspy.LasData(header)
    theta = np.tile(np.arange(100) * (2 * np.pi / 100), 150)
    z = np.repeat(np.linspace(0, 3, 150), 100)
    xyz = np.column_stack((np.cos(theta) * 0.15, np.sin(theta) * 0.15, z))
    id_name = 'LiDARAgent_Tree_ID' if mixed_case else 'lidaragent_tree_id'
    label_name = 'LiDARAgent_Wood_Leaf' if mixed_case else 'lidaragent_wood_leaf'
    if ids is not None:
        xyz = np.concatenate((xyz, xyz + [4, 0, 0]))
        las.add_extra_dim(laspy.ExtraBytesParams(name=id_name, type=id_dtype))
    if labels is not None:
        las.add_extra_dim(laspy.ExtraBytesParams(name=label_name, type=label_dtype))
    las.x, las.y, las.z = xyz.T
    if ids is not None:
        las[id_name] = np.repeat(ids, 15000)
    if labels is not None:
        las[label_name] = np.resize(labels, len(xyz))
    path = tmp_path / ('cloud.laz' if compressed else 'cloud.las')
    las.write(path)
    return path


def invoke(source, output_path, **kwargs):
    module = importlib.import_module('tools.Segmentation.qsm_modeling')
    return asyncio.run(module.build_tree_qsm(str(source), output_path=str(output_path), **kwargs))


@pytest.fixture
def fit(monkeypatch):
    module = importlib.import_module('tools.Segmentation.qsm_modeling')
    received = []

    def fake_fit(points, directory):
        received.append(points)
        return {
            'start': np.array([[0., 0., 0.], [0., 0., 1.], [0., 0., 2.]]),
            'axis': np.array([[0., 0., 1.], [0., 0., 1.], [1., 0., 0.]]),
            'radius': np.array([0.15, 0.13, 0.04]),
            'length': np.array([1., 2., 0.3]),
            'parent': np.array([-1, 0, 1]),
            'extension': np.array([1, 0, 0]),
            'branch': np.array([0, 0, 1]),
            'BranchOrder': np.array([0, 0, 1]),
            'PositionInBranch': np.array([0, 1, 0]),
            'mad': np.zeros(3),
            'SurfCov': np.ones(3),
        }, {'engine': 'PyTLidar', 'version': '1.1.2', 'python': '3.10.20', 'settings': {},
            'metrics': {'DBHqsm': 0.26, 'DBHcyl': 0.25, 'NumberBranches': 1}}

    monkeypatch.setattr(module, '_fit_tree', fake_fit)
    return received


def test_direct_wood_produces_readable_archive(tmp_path, fit):
    result = invoke(cloud(tmp_path, compressed=True), tmp_path, wood_only=True, coordinate_unit='m')
    assert result['status'] == 'success', result
    assert len(fit[0]) == 15000
    with zipfile.ZipFile(result['output_path']) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == {'qsm_cylinders.csv', 'qsm_summary.csv', 'run.json', 'tree_1.ply'}
        table = list(csv.DictReader(io.StringIO(archive.read('qsm_cylinders.csv').decode())))
        assert [row['tree_id'] for row in table] == ['1'] * 3
        assert [row['parent_id'] for row in table] == ['-1', '0', '1']
        assert [float(table[0][key]) for key in ('start_x', 'start_y', 'start_z')] == pytest.approx([-0.15, -0.15, 0.0])
        summary = next(csv.DictReader(io.StringIO(archive.read('qsm_summary.csv').decode())))
        assert summary['status'] == 'success'
        assert float(summary['dbh_m']) == 0.25
        assert float(summary['branch_volume_m3']) == pytest.approx(np.pi * 0.04**2 * 0.3)
        assert archive.read('tree_1.ply').startswith(b'ply\nformat ascii 1.0\n')
        assert json.loads(archive.read('run.json'))['trees'][0]['tree_id'] == 1


def test_qsm_worker_does_not_read_mcp_stdin(tmp_path, monkeypatch):
    module = importlib.import_module('tools.Segmentation.qsm_modeling')
    worker = tmp_path / 'qsm_worker.py'
    worker.write_text(
        'import pathlib, sys, numpy as np\n'
        'if sys.stdin.buffer.read():\n'
        '    raise SystemExit("worker inherited the MCP input stream")\n'
        'directory = pathlib.Path(sys.argv[1])\n'
        f'np.savez(directory / "cylinders.npz", **dict.fromkeys({module.CYLINDER_FIELDS!r}, [0]))\n'
        '(directory / "engine.json").write_text("{}", encoding="utf-8")\n',
        encoding='utf-8',
    )
    inherited = tmp_path / 'mcp_input'
    inherited.write_bytes(b'pending MCP message')
    run = module.subprocess.run

    def run_with_parent_stdin(*args, **kwargs):
        with inherited.open('rb') as stream:
            kwargs.setdefault('stdin', stream)
            return run(*args, **kwargs)

    monkeypatch.setattr(module, '__file__', str(tmp_path / 'qsm_modeling.py'))
    monkeypatch.setattr(module.subprocess, 'run', run_with_parent_stdin)
    monkeypatch.setenv('LIDARAGENT_QSM_PYTHON', sys.executable)
    cylinders, _ = module._fit_tree(np.zeros((1, 3)), tmp_path / 'work')
    assert set(cylinders) == set(module.CYLINDER_FIELDS)


@pytest.mark.parametrize('mixed_case', [False, True])
def test_labeled_instances_filter_wood_and_preserve_ids(tmp_path, fit, mixed_case):
    source = cloud(tmp_path, labels=[1, 1, 1, 1, 2], ids=[31, 14], crs=32650, mixed_case=mixed_case)
    result = invoke(source, tmp_path, tree_ids=[14, 31])
    assert result['status'] == 'success', result
    assert [len(points) for points in fit] == [12000, 12000]
    assert [tree['tree_id'] for tree in result['data']['trees']] == [14, 31]
    assert all(tree['wood_source'] == 'lidaragent_wood_leaf' for tree in result['data']['trees'])


@pytest.mark.parametrize(
    ('las_options', 'tool_options', 'message'),
    [({}, {'wood_only': True}, 'coordinate_unit'),
     ({'crs': 4326}, {'coordinate_unit': 'm', 'wood_only': True}, '米'),
     ({}, {'coordinate_unit': 'm'}, 'wood_only'),
     ({'labels': [2]}, {'coordinate_unit': 'm', 'wood_only': True}, '木质点'),
     ({'labels': [1, 2, 2]}, {'coordinate_unit': 'm'}, '10000'),
     ({'labels': [1, 1, 3]}, {'coordinate_unit': 'm'}, '0、1、2'),
     ({'labels': [1], 'label_dtype': np.int32}, {'coordinate_unit': 'm'}, 'uint8'),
     ({'ids': [4, 6], 'id_dtype': np.uint32}, {'coordinate_unit': 'm', 'wood_only': True, 'tree_ids': [4]}, 'int32'),
     ({'ids': [4, 6]}, {'coordinate_unit': 'm', 'wood_only': True}, 'tree_ids'),
     ({'ids': [4, 6]}, {'coordinate_unit': 'm', 'wood_only': True, 'tree_ids': [8]}, '8')],
)
def test_invalid_input_is_rejected_before_model(tmp_path, fit, las_options, tool_options, message):
    result = invoke(cloud(tmp_path, **las_options), tmp_path, **tool_options)
    assert result['status'] == 'error'
    assert message in result['message']
    assert result['output_path'] is None
    assert not fit


def test_invalid_cylinder_graph_never_publishes_archive(tmp_path, monkeypatch, fit):
    module = importlib.import_module('tools.Segmentation.qsm_modeling')
    valid_fit = module._fit_tree

    def cyclic(points, directory):
        cylinder, engine = valid_fit(points, directory)
        cylinder['parent'][1:] = [2, 1]
        return cylinder, engine

    monkeypatch.setattr(module, '_fit_tree', cyclic)
    result = invoke(cloud(tmp_path), tmp_path, coordinate_unit='m', wood_only=True)
    assert result['status'] == 'error'
    assert '拓扑' in result['message']
    assert not list(tmp_path.rglob('*.zip'))
