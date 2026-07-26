import numpy as np

# utility
from numba import prange
from intact.tools import cjit, pjit
from intact.specials import loglambert

# typing
from intact.types import fmat
from intact.dynamics.types import param
from intact.dynamics.types import state

# numba types
from numba import types
from intact.types import jitfmat
from intact.dynamics.types import jitparam
from intact.dynamics.types import jitstate


_LATENT_MIN = np.float64(1e-12)
_LATENT_MAX = np.float64(1e3)
# ``y`` is exponentiated in both state updates.  This range leaves ample
# room for the log-count state while keeping those exponentials finite.
_LOG_STATE_MIN = np.float64(-50.0)
_LOG_STATE_MAX = np.float64(50.0)


@pjit(jitfmat(jitparam, jitstate, jitfmat, jitfmat, types.f8))
def opt_int(param: param, state: state, numer: fmat, denom: fmat, eta: float) -> fmat:
    # unpack
    rate, coef, sig, lamb = param
    y, I, u = state
    y = np.clip(y, _LOG_STATE_MIN, _LOG_STATE_MAX)
    y = np.where(np.isnan(y), 0.0, y)
    I = np.clip(I, _LATENT_MIN, _LATENT_MAX)
    I = np.where(np.isnan(I), _LATENT_MIN, I)

    # calc moment
    a, b, c = np.zeros_like(I), denom, numer * I
    for t in prange(I.shape[0]):
        for j in range(I.shape[1]):
            if u[t, j] == 0:
                a[t] += (np.outer(coef[j], coef[j]) @ I[t]) / sig[j]
        b[t] += (((y[t + 1] - y[t] - rate - u[t]) / sig) * (u[t] == 0)) @ coef
        b[t] += lamb * np.exp(-(y[t] + y[t + 1]) / 2)
        c[t] += lamb

    # update
    factor = np.ones_like(I)
    for t in prange(I.shape[0]):
        for j in range(I.shape[1]):
            if a[t, j] == 0:
                factor[t, j] = c[t, j] / (b[t, j] * I[t, j])
            elif 0 <= b[t, j] * I[t, j]:
                B = b[t, j] * I[t, j]
                D = B * B + 4 * a[t, j] * c[t, j] * I[t, j]
                factor[t, j] = -c[t, j] / (-0.5 * (B + np.sqrt(D)))
            else:
                B = b[t, j] * I[t, j]
                D = B * B + 4 * a[t, j] * c[t, j] * I[t, j]
                factor[t, j] = (-0.5 * (B - np.sqrt(D))) / (a[t, j] * I[t, j])
    # Keep an invalid closed-form update neutral, rather than propagating a
    # NaN/inf through the latent state.  A nonnegative integral also avoids
    # zero denominators in the next update.
    factor = np.where(np.isnan(factor), 1.0, np.clip(factor, 0.0, _LATENT_MAX))
    I *= 1 - eta + eta * factor
    I = np.clip(I, _LATENT_MIN, _LATENT_MAX)
    I = np.where(np.isnan(I), _LATENT_MIN, I)

    return I


@pjit(jitfmat(jitparam, jitstate, types.f8))
def opt_log(param: param, state: state, eta: float) -> fmat:
    # unpack
    rate, coef, sig, lamb = param
    y, I, u = state
    y = np.clip(y, _LOG_STATE_MIN, _LOG_STATE_MAX)
    y = np.where(np.isnan(y), 0.0, y)
    I = np.clip(I, _LATENT_MIN, _LATENT_MAX)
    I = np.where(np.isnan(I), _LATENT_MIN, I)

    # allocate delta and calc moment
    delta = np.empty_like(y)
    ratio = I * np.exp(-(y[1:] + y[:-1]) / 2)
    error = (y[1:] - y[:-1] - rate + I @ coef.T) * (u == 0)

    # optimize
    # t = 1
    a, c = 2 / sig, (lamb / 2) * ratio[0]
    b = -error[0] / sig + lamb / 2
    delta[0] = loglambert(np.log(c / a) + (b / a)) - b / a

    # t = 2, ..., T-1
    for t in prange(1, I.shape[0]):
        a, c = 4 / sig, (lamb / 2) * (ratio[t - 1] + ratio[t])
        b = (error[t - 1] - error[t]) / sig + lamb
        delta[t] = loglambert(np.log(c / a) + (b / a)) - b / a

    # t = T
    a, c = 2 / sig, (lamb / 2) * ratio[-1]
    b = error[-1] / sig + lamb / 2
    delta[-1] = loglambert(np.log(c / a) + (b / a)) - b / a

    delta = np.where(
        np.isnan(delta), 0.0, np.clip(delta, _LOG_STATE_MIN, _LOG_STATE_MAX)
    )
    updated_y = np.clip(y + eta * delta, _LOG_STATE_MIN, _LOG_STATE_MAX)
    return np.where(np.isnan(updated_y), 0.0, updated_y)


@cjit(jitfmat(jitparam, jitstate))
def opt_u(param: param, state: state) -> fmat:
    # unpack
    rate, coef, sig, lamb = param
    y, I, u = state

    # calc cost per one input
    cost = np.log2(u.shape[0]) + np.log2(u.shape[1]) + 64

    # reset input
    u.fill(np.float64(0))

    # optimize
    error = np.ascontiguousarray((y[1:] - (y[:-1] + rate - I @ coef.T)).T)
    for j in prange(error.shape[0]):
        e_sum = np.sum(error[j] * error[j])
        top_t = np.argsort(error[j] * error[j])
        for k in range(len(top_t) - 1, -1, -1):
            n_sum = e_sum - error[j, top_t[k]] * error[j, top_t[k]]
            prev = len(I) * np.log2(e_sum / len(I)) / 2
            next = len(I) * np.log2(n_sum / len(I)) / 2
            if cost < prev - next:
                e_sum = n_sum
                u[top_t[k], j] = error[j, top_t[k]]
                
            else:
                break

    return u
