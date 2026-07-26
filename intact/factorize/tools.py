import numpy as np
from numba import types
from intact.tools import cjit
from intact.types import data, jitdata
from intact.types import pcg64, jitpcg64
from intact.factorize.types import proj, jitproj


@cjit(jitproj(jitdata, types.i8, types.i8, jitpcg64))
def randproj(data: data, c_rank: int, z_rank: int, rng: pcg64) -> proj:
    # unzip
    _, count, shape = data
    dim = shape[:-1]

    # calc moment
    mean, var = np.mean(count), np.var(count)
    sigma = np.sqrt(np.log(1 + var / mean)) / len(dim) ** 2
    mu = (np.log(mean) - 0.5 * (sigma**2)) / len(dim)

    # random initialize
    # projection
    pcore = rng.lognormal(0, 1, ((c_rank, z_rank)))
    pcomp = rng.lognormal(mu, sigma, (len(dim), max(dim), c_rank))

    return pcore, pcomp
