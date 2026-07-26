import numpy as np

# utility
from numba import prange
from intact.tools import pjit

# typing
from intact.dynamics.types import param
from intact.dynamics.types import state

# numba types
from numba import types
from intact.dynamics.types import jitparam
from intact.dynamics.types import jitstate


# The latent state is on a log scale, so values much larger than this are not
# useful for the dynamics and can make the next update overflow.  Keep the
# same finite bound for all learned dynamic parameters; ``sig`` still has its
# own positive lower bound because it is used as a divisor.
_PARAMETER_MAX = np.float64(1e3)
_SIGMA_MIN = np.float64(1e-3)


@pjit(jitparam(jitparam, jitstate, types.f8))
def opt_theta(param: param, state: state, eta: float) -> param:
    # unpack
    rate, coef, sig, lamb = param
    y, I, u = state

    # calc moment
    mean_d = np.zeros((y.shape[1]))
    mean_I = np.zeros((I.shape[1]))
    cov_dd = np.zeros((y.shape[1], y.shape[1]))
    cov_dI = np.zeros((y.shape[1], I.shape[1]))
    cov_II = np.zeros((I.shape[1], I.shape[1]))
    for t in prange(I.shape[0]):
        mean_d += y[t + 1] - y[t] - u[t]
        mean_I += I[t]
        cov_dd += np.outer(y[t + 1] - y[t] - u[t], y[t + 1] - y[t] - u[t])
        cov_dI += np.outer(y[t + 1] - y[t] - u[t], I[t])
        cov_II += np.outer(I[t], I[t])
    mean_d = mean_d / I.shape[0]
    mean_I = mean_I / I.shape[0]
    cov_dd = cov_dd / I.shape[0] - np.outer(mean_d, mean_d)
    cov_dI = cov_dI / I.shape[0] - np.outer(mean_d, mean_I)
    cov_II = cov_II / I.shape[0] - np.outer(mean_I, mean_I)

    # optimize coef
    A, B = np.minimum(cov_dI, 0), np.minimum(cov_II, 0)
    C, D = np.maximum(cov_dI, 0), np.maximum(cov_II, 0)
    numerator = -(A + coef @ B)
    denominator = np.maximum(C + coef @ D, 1e-64)
    factor = np.sqrt(np.maximum(numerator / denominator, 0.0))
    # A degenerate moment can produce NaN (for example, inf / inf).  Decay
    # that update instead of allowing a non-finite coefficient to propagate.
    factor = np.where(np.isnan(factor), 0.0, np.minimum(factor, _PARAMETER_MAX))
    coef *= 1 - eta + eta * factor
    coef = np.clip(coef, 0.0, _PARAMETER_MAX)

    # optimize rate
    updated_rate = np.clip(mean_d + coef @ mean_I, -_PARAMETER_MAX, _PARAMETER_MAX)
    rate = np.where(np.isnan(updated_rate), 0.0, updated_rate)

    # optimize sigma
    sigma = cov_dd + cov_dI @ coef.T + coef @ cov_dI.T + coef @ cov_II @ coef.T
    updated_sig = np.clip(
        np.ascontiguousarray(np.diag(sigma)), _SIGMA_MIN, _PARAMETER_MAX
    )
    sig = np.where(np.isnan(updated_sig), _SIGMA_MIN, updated_sig)

    return rate, coef, sig, lamb
