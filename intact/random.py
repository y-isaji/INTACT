import numpy as np
from numba import types
from intact.tools import cjit

LCG_MUL = np.uint64(6364136223846793005)
LCG_INC = np.uint64(1442695040888963407)
INV_2_53 = np.float64(1.0 / 9007199254740992.0)


@cjit(types.Tuple((types.u8, types.f8))(types.u8))
def random(state: np.uint64) -> tuple[np.uint64, np.float64]:
    # 64-bit Linear congruential generators
    state = state * LCG_MUL + LCG_INC
    value = ((state >> 11) + 0.5) * INV_2_53
    return state, value  # type: ignore
