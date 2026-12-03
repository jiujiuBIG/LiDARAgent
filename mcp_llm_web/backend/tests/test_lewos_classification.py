import asyncio
import csv
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import laspy
import numpy as np
import pytest
from pyproj import CRS


def make_cloud(path, *, epsg=32650, trees=False, count=240):
    header = laspy.LasHeader(point_format=7, version='1.4')
    header.offsets = [1000, 2000, 10]
    if epsg:
        header.add_crs(CRS.from_epsg(epsg))
    cloud = laspy.LasData(header)
    cloud.add_extra_dim(laspy.ExtraBytesParams(name='source_id', type=np.uint64))
    if trees:
        cloud.add_extra_dim(laspy.ExtraBytesParams(name='LiDARAgent_Tree_ID', type=np.int32))
    index = np.arange(count)
    cloud.x = 1000 + index * 0.02
    cloud.y = 2000 + index * 0.05
    cloud.z = 10 + index * 0.03
    cloud.classification = np.where(index == 2, 2, 5)
    cloud.intensity = index
    cloud.source_id = np.uint64(2**63) + index.astype(np.uint64)
    if trees:
        cloud['LiDARAgent_Tree_ID'] = np.where(index % 2 == 0, 3, 7)
    cloud.write(path)
    return path


@pytest.mark.parametrize('trees', [False, True])
def test_lewos_preserves_source_records_and_assigns_only_selected_tree(tmp_path, monkeypatch, trees):
    from tools.Segmentation import lewos_classification as lewos

    source = make_cloud(tmp_path / 'input.laz', trees=trees)
    observed = []

    def predict(points, threshold):
        observed.append((len(points), threshold))
        return np.arange(len(points)) % 2

    monkeypatch.setattr(lewos, '_predict_labels', predict)
    result = asyncio.run(lewos.classify_leaf_wood_lewos(
        str(source), str(tmp_path / 'out'), ft_threshold=.15, tree_ids=[7] if trees else None,
    ))
    assert result['status'] == 'success', result
    assert observed == [(120 if trees else 239, .15)]
    package = Path(result['output_path'])
    path = package.with_name('leaf_wood.las')
    original, output = laspy.read(source), laspy.read(path)
    assert len(original.points) == len(output.points)
    assert output.header.parse_crs() == original.header.parse_crs()
    np.testing.assert_array_equal(output.header.offsets, original.header.offsets)
    np.testing.assert_array_equal(output.header.scales, original.header.scales)
    for field in original.points.array.dtype.names:
        np.testing.assert_array_equal(output.points.array[field], original.points.array[field])
    labels = output['lidaragent_wood_leaf']
    assert labels.dtype == np.uint8
    assert labels[2] == 0
    chosen = labels[1::2] if trees else labels[np.arange(240) != 2]
    assert set(chosen) == {1, 2}
    if trees:
        assert (labels[::2] == 0).all()
    with ZipFile(package) as archive:
        assert set(archive.namelist()) == {'leaf_wood.las', 'leaf_wood_summary.csv'}
        assert archive.testzip() is None
        summary = list(csv.DictReader(archive.read('leaf_wood_summary.csv').decode().splitlines()))
    assert [row['tree_id'] for row in summary] == ['7' if trees else '1']
    assert int(summary[0]['wood_points']) + int(summary[0]['leaf_points']) == observed[0][0]


@pytest.mark.parametrize(('epsg', 'count', 'tree_ids', 'unit', 'message'), [
    (4326, 240, None, 'metre', '米制'),
    (None, 240, None, None, '米制'),
    (32650, 0, None, None, '空'),
    (32650, 240, [99], None, '99'),
    (32650, 240, [], None, 'tree_ids'),
])
def test_lewos_invalid_inputs_fail_before_inference(tmp_path, monkeypatch, epsg, count, tree_ids, unit, message):
    from tools.Segmentation import lewos_classification as lewos

    source = make_cloud(tmp_path / 'input.las', epsg=epsg, trees=True, count=count)
    monkeypatch.setattr(lewos, '_predict_labels', lambda *_: pytest.fail('unexpected prediction'))
    result = asyncio.run(lewos.classify_leaf_wood_lewos(
        str(source), str(tmp_path / 'out'), tree_ids=tree_ids, coordinate_unit=unit,
    ))
    assert result['status'] == 'error', result
    assert message in result['message']
    assert not (tmp_path / 'out').exists()


def test_lewos_point_limit_is_checked_from_header(tmp_path, monkeypatch):
    from tools.Segmentation import lewos_classification as lewos

    source = make_cloud(tmp_path / 'input.las')
    monkeypatch.setattr(lewos, 'MAX_POINTS', 239)
    result = asyncio.run(lewos.classify_leaf_wood_lewos(str(source), str(tmp_path / 'out')))
    assert result['status'] == 'error' and '上限' in result['message']


def test_wood_tool_artifacts_are_downloadable_and_only_lewos_las_is_reusable(tmp_path, monkeypatch):
    from app.api.chat import downloadable_tool_result, reusable_result_file
    from app.core.config import settings

    monkeypatch.setattr(settings, 'RESULTS_DIR', tmp_path)
    def message(tool, package):
        return SimpleNamespace(role='assistant', tool_results=json.dumps([
            {'tool': tool, 'result': {'status': 'success', 'output_path': str(package)}}
        ]))

    sidecar = tmp_path / 'leaf_wood.las'
    sidecar.touch()
    lewos = tmp_path / 'leaf_wood.zip'
    qsm = tmp_path / 'qsm.zip'
    lewos.touch()
    qsm.touch()
    lewos_msg = message('classify_leaf_wood_lewos', lewos)
    qsm_msg = message('build_tree_qsm', qsm)
    assert downloadable_tool_result(lewos_msg)[0] == lewos
    assert reusable_result_file(lewos_msg) == (sidecar, 'leaf_wood')
    assert downloadable_tool_result(qsm_msg)[0] == qsm
    assert reusable_result_file(qsm_msg) is None


def test_deepseek_qsm_uses_classified_sidecar_and_inherits_metric_basis(tmp_path, monkeypatch):
    from app.core.config import settings
    from app.services.deepseek_workflow import run_deepseek_workflow
    from app.services.llm_service import llm_service
    from app.services.mcp_service import LEWOS_TOOL, QSM_TOOL, mcp_service

    package = tmp_path / 'leaf_wood.zip'
    sidecar = tmp_path / 'leaf_wood.las'
    package.touch()
    sidecar.touch()
    monkeypatch.setattr(settings, 'RESULTS_DIR', tmp_path)
    monkeypatch.setattr(mcp_service, 'all_tools', {LEWOS_TOOL: {}, QSM_TOOL: {}})
    calls = []

    class Turn:
        content = 'Done'

        def __init__(self, tool=None, **arguments):
            self.tool_calls = [SimpleNamespace(
                id=tool, function=SimpleNamespace(name=tool, arguments=json.dumps(arguments)),
            )] if tool else []

        def model_dump(self, **_):
            return {'role': 'assistant', 'content': self.content}

    turns = iter([Turn(LEWOS_TOOL, coordinate_unit='m', ft_threshold=.15), Turn(QSM_TOOL), Turn()])

    async def model(messages, tools):
        assert {LEWOS_TOOL, QSM_TOOL} <= {tool['function']['name'] for tool in tools}
        return next(turns)

    async def call(name, query, files, arguments):
        calls.append((name, files[0]['file_path'], arguments))
        return {'status': 'success', 'output_path': str(package if name == LEWOS_TOOL else tmp_path / 'qsm.zip')}

    monkeypatch.setattr(llm_service, 'deepseek_tool_turn', model)
    monkeypatch.setattr(mcp_service, 'call_tool', call)
    source = {'filename': 'original.las', 'file_path': str(tmp_path / 'original.las')}
    _, entries, primary = asyncio.run(run_deepseek_workflow('LeWoS then QSM', [], [source], None))
    assert calls == [(LEWOS_TOOL, source['file_path'], {'coordinate_unit': 'm', 'ft_threshold': .15}),
                     (QSM_TOOL, str(sidecar), {'coordinate_unit': 'm'})]
    assert entries[0]['tool'] == QSM_TOOL
    assert primary['output_path'] == str(tmp_path / 'qsm.zip')
