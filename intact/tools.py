import numpy as np
from numba import njit, prange, types
from intact.types import ivec, jitivec
from intact.types import fvec, jitfvec
from intact.types import fmat, jitfmat
from intact.types import cube, jitcube


def cjit(*args, **kwargs):
    config = dict(cache=True)
    config.update(kwargs)
    return njit(*args, **config)


def pjit(*args, **kwargs):
    config = dict(cache=True, parallel=True)
    config.update(kwargs)
    return njit(*args, **config)


@cjit(jitfvec(jitcube, jitivec, jitfvec))
def product(comp: cube, index: ivec, buffer: fvec) -> fvec:
    buffer.fill(1.0)
    for k in range(comp.shape[0]):
        buffer *= comp[k, index[k]]
    return buffer


@cjit(jitfvec(jitcube, jitivec, types.i8, jitfvec))
def partial(comp: cube, index: ivec, skip: int, buffer: fvec) -> fvec:
    buffer.fill(1.0)
    for k in range(comp.shape[0]):
        if k != skip:
            buffer *= comp[k, index[k]]
    return buffer


@pjit(jitfmat(jitfmat, types.i8))
def smoothing(z: fmat, w: int) -> fmat:
    s = np.empty_like(z)
    for t in prange(z.shape[0]):
        window = z[max(0, t - w) : min(t + w, len(z))]
        s[t] = np.sum(window, axis=0) / len(window)
    return s
