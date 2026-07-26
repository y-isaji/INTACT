import numpy as np
import numpy.typing as npt
from numba import types

# typing
# vector
type ivec = npt.NDArray[np.int64]
type imat = npt.NDArray[np.int64]

type fvec = npt.NDArray[np.float64]
type fmat = npt.NDArray[np.float64]
type cube = npt.NDArray[np.float64]

# tuples
type fvecs = tuple[fvec, fvec]
type fmats = tuple[fmat, fmat]
type cubes = tuple[cube, cube]

# random generator
type pcg64 = np.random.Generator

# dataset
type data = tuple[imat, fvec, ivec]


# vector
jitivec = types.Array(types.i8, ndim=1, layout="C", readonly=True)
jitimat = types.Array(types.i8, ndim=2, layout="C", readonly=True)

jitfvec = types.Array(types.f8, ndim=1, layout="C", readonly=False)
jitfmat = types.Array(types.f8, ndim=2, layout="C", readonly=False)
jitcube = types.Array(types.f8, ndim=3, layout="C", readonly=False)

# tuples
jitfvecs = types.UniTuple(jitfvec, 2)
jitfmats = types.UniTuple(jitfmat, 2)
jitcubes = types.UniTuple(jitcube, 2)

# random generator
jitpcg64 = types.NumPyRandomGeneratorType(types.NumPyRandomBitGeneratorType("PCG64"))

# dataset
jitdata = types.Tuple((jitimat, jitfvec, jitivec))
