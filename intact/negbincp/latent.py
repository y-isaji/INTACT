import numpy as np

# utility
from numba import prange
from intact.tools import cjit, pjit
from intact.tools import product
from intact.random import random

# typing
from intact.types import fmat, fmats
from intact.types import cubes, data
from intact.types import pcg64
from intact.negbincp.types import proj

# numba types
from numba import types
from intact.types import jitfmat, jitfmats
from intact.types import jitcubes, jitdata
from intact.types import jitpcg64
from intact.negbincp.types import jitproj


@cjit(types.void(jitdata, jitproj, jitfmat, types.f8, types.u8, jitfmats))
def _inner(data: data, proj: proj, stat: fmat, frac: float, seed: int, buffer: fmats) -> None:
    # unpack
    index, count, shape = data
    pcore, pcomp, rcore, rcomp = proj

    # compute moment
    numer, denom = buffer
    numer.fill(np.float64(0))
    denom.fill(np.float64(0))

    # allocate buffer
    pbuff = np.empty((pcomp.shape[2]))
    rbuff = np.empty((rcomp.shape[2]))

    # random sampling
    k, qlog = -1, np.log1p(-frac)
    rng = np.uint64(seed)
    while True:
        # geometric skip sampling
        rng, u = random(rng)
        k += int(np.log(u) / qlog) + 1
        if k >= len(count):
            break

        # partial reconst
        i, x = index[k], count[k]
        part = product(pcomp, i, pbuff) @ pcore
        rate = product(rcomp, i, rbuff) @ rcore
        xhat = part @ stat[i[-1]]

        # moment
        numer[i[-1]] += (x / xhat) * part
        denom[i[-1]] += (rate * x + 1) / (rate * xhat + 1) * part

    return


@pjit(jitfmats(jitdata, jitproj, jitfmat, types.f8, jitpcg64, jitcubes))
def zmoment(data: data, proj: proj, stat: fmat, frac: float, rng: pcg64, buffer: cubes) -> fmats:
    # unpack
    index, count, shape = data
    pcore, pcomp, rcore, rcomp = proj

    # compute moment parallely
    numer, denom = buffer
    thread = len(numer)
    pload = (len(count) + thread - 1) // thread
    seeds = rng.integers(0, np.iinfo(np.uint64).max, thread, dtype=np.uint64)
    for p in prange(thread):
        # split dataset and compute its moment
        s, e = p * pload, min((p + 1) * pload, len(count))
        part = index[s:e], count[s:e], shape
        _inner(part, proj, stat, frac, seeds[p], (numer[p], denom[p]))

    # aggrigate
    numer = np.sum(numer, axis=0)
    denom = np.sum(denom, axis=0)

    return numer, denom


@pjit(types.Tuple((jitproj, jitfmat))(jitdata, jitproj, jitfmat, types.f8, types.f8, jitpcg64, jitcubes))
def opt_z(data: data, proj: proj, stat: fmat, frac: float, eta: float, rng: pcg64, buffer: cubes) -> tuple[proj, fmat]:
    # calc moment
    numer, denom = zmoment(data, proj, stat, frac, rng, buffer)

    # update
    factor = np.ones_like(numer)
    for i in range(stat.shape[0]):
        for j in range(stat.shape[1]):
            if denom[i, j] != 0:
                factor[i, j] = numer[i, j] / denom[i, j]
    stat *= 1 - eta + eta * factor

    # scaling factor
    scale = np.zeros(stat.shape[1])
    for t in range(stat.shape[0]):
        for j in range(stat.shape[1]):
            if stat[t, j] > scale[j]:
                scale[j] = stat[t, j]

    # scaling component matrix
    for t in range(stat.shape[0]):
        for j in range(stat.shape[1]):
            stat[t, j] /= scale[j]

    # scaling core matrix
    pcore, pcomp, rcore, rcomp = proj
    for i in range(pcore.shape[0]):
        for j in range(pcore.shape[1]):
            pcore[i, j] *= scale[j]

    return (pcore, pcomp, rcore, rcomp), stat
