"""Reproduce the exact ridge readout from a local set of normal equations.

This replays the final fit without running a detector, accessing the original
pages or using a GPU. It never silently accepts numerically different weights.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from . import iris_projection as ip
from .runtime import digest, local

SCHEMA = 'iris-normal-equations-1'
REG = {'face32':.5,'face44':.5,'iris34':.18,'iris56':.18,'eye56':.5}
DEPTH = 768


def read_block(path,layers,signature):
    n = layers*DEPTH*(DEPTH+1)
    if path.stat().st_size!=n*4 or digest(path)!=ip.signature(signature):
        raise ValueError('Нарушена целостность матрицы')
    values = np.fromfile(path,dtype='<f4',count=n)
    if values.size!=n or not np.isfinite(values).all():
        raise ValueError('Повреждены значения матрицы')
    z = values.reshape(layers,DEPTH,DEPTH+1)
    return z[:,:,:-1].copy(),z[:,:,-1].copy()


def fit(matrix,rhs,reg):
    if (matrix.ndim!=3 or matrix.shape[1:]!=(DEPTH,DEPTH) or matrix.shape[:2]!=rhs.shape
            or not np.isfinite(matrix).all() or not np.isfinite(rhs).all()
            or not np.allclose(matrix,matrix.transpose(0,2,1),rtol=1e-4,atol=2e-5)):
        raise ValueError('Некорректная матрица признаков')
    corrected = matrix.copy()
    for block in corrected:
        block.flat[::DEPTH+1] += reg
    return np.stack([np.linalg.solve(m,b) for m,b in zip(corrected,rhs)])


def recover(root,revision,encoders):
    revision = ip.signature(revision)
    target = local(root,Path('Result/Recovery/Eyes')/(revision+'-training'))
    recipe = local(target,Path('fit.json'))
    if recipe.stat().st_size>8192:
        raise ValueError('Слишком большое описание обучения')
    data = json.loads(recipe.read_bytes())
    if (data.get('schema')!=SCHEMA or data.get('revision')!=revision or data.get('encoders')!=encoders
            or data.get('regularization')!=REG or set(data.get('parts',{}))!=set(ip.BLOCKS)):
        raise ValueError('Неподходящий набор для повторения обучения')
    weights = {}
    for key,count in ip.BLOCKS.items():
        a,b = read_block(local(target,Path(key+'.f32')),count,data['parts'][key])
        weights[key] = fit(a,b,REG[key])
    blob = ip.serialize(weights,data['corpus'],encoders)
    if hashlib.sha256(blob).hexdigest()!=revision:
        raise ValueError('Повторная подгонка не совпала. Проверьте версии NumPy и BLAS или верните архив .mkiris')
    return blob
