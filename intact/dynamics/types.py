import numpy as np
from numba import types
from intact.types import fvec, jitfvec
from intact.types import fmat, jitfmat

type param = tuple[fvec, fmat, fvec, np.float64]
jitparam = types.Tuple((jitfvec, jitfmat, jitfvec, types.f8))

type state = tuple[fmat, fmat, fmat]
jitstate = types.Tuple((jitfmat, jitfmat, jitfmat))
