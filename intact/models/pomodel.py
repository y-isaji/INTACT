import numpy as np

# utility
from intact.tools import cjit, pjit
from intact.tools import product
from intact import factorize
from intact import dynamics
from intact.tools import smoothing

# types and numba types
from numba import types
from intact.types import fvec, jitfvec
from intact.types import data, jitdata
from intact.types import cubes, jitcubes
from intact.types import pcg64, jitpcg64
from intact.factorize.types import proj, jitproj
from intact.dynamics.types import param, jitparam
from intact.dynamics.types import state, jitstate

type model = tuple[proj, param, state]
jitmodel = types.Tuple((jitproj, jitparam, jitstate))

type buffer = tuple[cubes, cubes, cubes]
jitbuffer = types.UniTuple(jitcubes, 3)


@cjit(jitmodel(jitdata, types.i8, types.i8, types.f8, jitpcg64))
def randinit(data: data, c_rank: int, z_rank: int, lamb: float, rng: pcg64) -> model:
    nproj = factorize.randproj(data, c_rank, z_rank, rng)
    param, state = dynamics.randparam(data, z_rank, lamb, rng)
    return nproj, param, state


@cjit(jitbuffer(jitmodel, types.i8))
def makebuffer(model: model, thread: int) -> buffer:
    # unpack
    nproj, param, (y, I, u) = model
    pcore, pcomp = nproj

    # allocate buffer
    # projection tensor core
    g_numer = np.empty((thread, pcore.shape[0], pcore.shape[1]))
    g_denom = np.empty((thread, pcore.shape[0], pcore.shape[1]))
    gbuffer = (g_numer, g_denom)

    # projection component
    c_numer = np.empty((thread, pcomp.shape[1], pcomp.shape[2]))
    c_denom = np.empty((thread, pcomp.shape[1], pcomp.shape[2]))
    cbuffer = (c_numer, c_denom)

    # latent
    z_numer = np.empty((thread, I.shape[0], I.shape[1]))
    z_denom = np.empty((thread, I.shape[0], I.shape[1]))
    zbuffer = (z_numer, z_denom)

    return gbuffer, cbuffer, zbuffer


@pjit(jitmodel(jitmodel))
def normalize(model: model) -> model:
    # unpack
    nproj, param, (y, I, u) = model
    pcore, pcomp = nproj

    # calc scale value
    shift = np.sum(y, axis=0) / y.shape[0]
    scale = np.exp(shift)

    # scaling latent state
    for t in range(I.shape[0]):
        for j in range(I.shape[1]):
            y[t, j] -= shift[j]
            I[t, j] /= scale[j]
    y[-1] -= shift

    # Absorb the latent-state scale into both terms that multiply I.  This
    # preserves the observation mean (G @ I) and the dynamics term (A @ I).
    for i in range(pcore.shape[0]):
        for j in range(pcore.shape[1]):
            pcore[i, j] *= scale[j]

    rate, coef, sig, lamb = param
    for i in range(coef.shape[0]):
        for j in range(coef.shape[1]):
            coef[i, j] *= scale[j]

    return (pcore, pcomp), (rate, coef, sig, lamb), (y, I, u)


@cjit(jitfvec(jitdata, jitmodel))
def reconst(data: data, model: model) -> fvec:
    # unpack
    index, count, _ = data
    nproj, param, (y, I, u) = model
    pcore, pcomp = nproj

    # allocate buffer
    pbuff = np.empty((pcomp.shape[2]))

    # reconst
    xhat = np.zeros_like(count, dtype=np.float64)
    for k in range(len(count)):
        i, t = index[k], index[k, -1]
        xhat[k] = product(pcomp, i, pbuff) @ pcore @ I[t]

    return xhat


@cjit(jitmodel(jitdata, jitmodel, types.f8, types.f8, jitpcg64, jitbuffer))
def warmup(data: data, model: model, frac: float, eta: float, rng: pcg64, buffer: buffer) -> model:
    # unpack
    gbuff, cbuff, zbuff = buffer
    nproj, param, (y, I, u) = model

    # optimize latent integral
    numer, denom = factorize.zmoment(data, nproj, I, frac, rng, zbuff)
    I = dynamics.opt_int(param, (y, I, u), numer, denom, eta)
    I = smoothing(I, 5)

    # optimize latent state
    y = dynamics.opt_log(param, (y, I, u), eta)

    # update parameter
    param = dynamics.opt_theta(param, (y, I, u), eta)

    # update projection core
    nproj = factorize.opt_g(data, nproj, I, frac, eta, rng, gbuff)

    # update projection component matrix
    nproj = factorize.citer(data, nproj, I, frac, eta, rng, cbuff)

    return nproj, param, (y, I, u)


@cjit(jitmodel(jitdata, jitmodel, types.f8, types.f8, jitpcg64, jitbuffer))
def iter(data: data, model: model, frac: float, eta: float, rng: pcg64, buffer: buffer) -> model:
    # unpack
    gbuff, cbuff, zbuff = buffer
    nproj, param, (y, I, u) = model

    # optimize latent state
    numer, denom = factorize.zmoment(data, nproj, I, frac, rng, zbuff)
    y, I, u = dynamics.ziter(param, (y, I, u), numer, denom, eta)

    # update parameter
    param = dynamics.opt_theta(param, (y, I, u), eta)

    # update projection core
    nproj = factorize.opt_g(data, nproj, I, frac, eta, rng, gbuff)

    # update projection component matrix
    nproj = factorize.citer(data, nproj, I, frac, eta, rng, cbuff)

    return nproj, param, (y, I, u)
