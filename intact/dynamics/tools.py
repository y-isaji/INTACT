import numpy as np

from numba import types
from intact.tools import cjit
from intact.types import fmat, jitfmat
from intact.types import data, jitdata
from intact.types import pcg64, jitpcg64
from intact.dynamics.types import param, jitparam
from intact.dynamics.types import state, jitstate

from intact.dynamics.opt_state import opt_int
from intact.dynamics.opt_state import opt_log
from intact.dynamics.opt_state import opt_u


@cjit(types.Tuple((jitparam, jitstate))(jitdata, types.i8, types.f8, jitpcg64))
def randparam(data: data, z_rank: int, lamb: float, rng: pcg64) -> tuple[param, state]:
    # latent initialize
    _, _, shape = data
    y = rng.normal(0, 1, (shape[-1] + 1, z_rank))
    I = rng.lognormal(0, 1, (shape[-1], z_rank))
    u = np.zeros((shape[-1], z_rank))

    # parameter initialize
    rate = np.zeros((z_rank))
    coef = rng.uniform(0.1, 1, size=(z_rank, z_rank))

    # optimize sigma
    sigma = np.cov(y[1:] - y[:-1] - rate + I @ coef.T, rowvar=False)
    sig = np.maximum(np.ascontiguousarray(np.diag(sigma)), 1)

    return (rate, coef, sig, lamb), (y, I, u)  # type: ignore


@cjit(jitstate(jitparam, jitstate, jitfmat, jitfmat, types.f8))
def ziter(param: param, state: state, numer: fmat, denom: fmat, eta: float) -> state:
    # unpack
    y, I, u = state

    # optimize latent integral
    I = opt_int(param, state, numer, denom, eta)

    # optimize latent state
    y = opt_log(param, (y, I, u), eta)

    # optimize input
    u = opt_u(param, (y, I, u))

    return (y, I, u)
