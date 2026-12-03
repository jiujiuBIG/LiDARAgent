"""Run the optional PyTLidar dependency in a dedicated Python process."""

import json
import os
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np


CYLINDER_FIELDS = (
    'start', 'axis', 'radius', 'length', 'parent', 'extension', 'branch', 'BranchOrder',
    'PositionInBranch', 'mad', 'SurfCov',
)


def main(directory):
    os.environ.setdefault('MPLBACKEND', 'Agg')
    try:
        from PyTLidar.treeqsm import treeqsm
        from PyTLidar.Utils.define_input import define_input
    except ImportError as exc:
        raise SystemExit(f'PyTLidar import failed: {exc}') from exc

    directory = Path(directory)
    points = np.load(directory / 'points.npy', allow_pickle=False)
    seed = 20261202
    np.random.seed(seed)
    params = define_input(points)[0]
    params.update(savemat=0, savetxt=0, plot=0, savepdf=0, disp=0)
    models, _ = treeqsm(points, params)
    if not isinstance(models, list) or len(models) != 1:
        raise SystemExit('PyTLidar did not return a valid model')

    model = models[0]
    cylinder = model['cylinder']
    np.savez(directory / 'cylinders.npz', **{key: cylinder[key] for key in CYLINDER_FIELDS})
    metrics = {key: float(model['treedata'][key]) for key in ('DBHqsm', 'DBHcyl', 'NumberBranches', 'TreeHeight')}
    distance = model.get('pmdistance', {})
    metadata = {
        'engine': 'PyTLidar',
        'version': version('PyTLidar'),
        'python': platform.python_version(),
        'dependencies': {key: version(key) for key in ('numpy', 'scipy', 'numba', 'llvmlite')},
        'numpy_seed': seed,
        'settings': json.loads(json.dumps(params, default=lambda item: item.tolist())),
        'metrics': {key: value if np.isfinite(value) else None for key, value in metrics.items()},
        'point_model_distance_m': {
            key: float(distance[key]) for key in ('TrunkMean', 'BranchMean')
            if key in distance and np.isfinite(distance[key])
        },
    }
    (directory / 'engine.json').write_text(json.dumps(metadata, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main(sys.argv[1])
