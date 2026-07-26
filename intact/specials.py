import numpy as np
from numba import vectorize, types


@vectorize([types.f8(types.f8)])
def digamma(x: np.float64) -> np.float64:
    # shift
    result = np.float64(0)
    while x < 12:
        result -= 1 / x
        x += 1
    result += np.log(x) - 0.5 / x

    # Asymptotic Bernoulli expansion
    z, a = 1 / x**2, [1 / 132, 1 / 240, 1 / 252, 1 / 120, 1 / 12]
    result += ((((-a[0] * z + a[1]) * z - a[2]) * z + a[3]) * z - a[4]) * z

    return result


@vectorize([types.f8(types.f8)])
def loglambert(x: np.float64) -> np.float64:
    if x < np.float64(-745.0):
        return np.float64(0.0)
    elif x <= np.float64(-354.0):
        return np.float64(np.exp(x))

    # initialize
    if x < -2:
        w = np.exp(x)
    elif 2 < x:
        w = x + (1 / x - 1) * np.log(x)
    else:
        w = np.exp(x) / (1 + np.exp(x))

    # halley iteration
    eps = np.finfo(np.float64).eps
    for _ in range(20):
        if w <= 0.0 or not np.isfinite(w):
            w = np.float64(np.finfo(np.float64).tiny)

        # derive
        p = w + np.log(w) - x
        q = 1 + 1 / w
        r = -1 / (w * w)

        # next step
        denom = 2.0 * q * q - p * r
        step = (2.0 * p * q) / denom
        w_new = w - step
        if w_new <= 0.0 or not np.isfinite(w_new):
            w_new = 0.5 * w

        # break check
        if np.abs(w_new - w) <= 4.0 * eps * max(1, np.abs(w_new)):
            return np.float64(w_new)
        w = w_new

    return np.float64(w)
