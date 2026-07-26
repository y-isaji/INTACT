import numpy as np

from numba import types
from intact.types import fvec, jitfvec
from intact.types import fmat, jitfmat
from intact.types import cube, jitcube

type proj = tuple[fmat, cube, fvec, cube]
jitproj = types.Tuple((jitfmat, jitcube, jitfvec, jitcube))
