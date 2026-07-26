import numpy as np

from numba import types
from intact.types import fmat, jitfmat
from intact.types import cube, jitcube

type proj = tuple[fmat, cube]
jitproj = types.Tuple((jitfmat, jitcube))
