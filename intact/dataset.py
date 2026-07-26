import numpy as np
import pandas as pd
from intact.types import data


def to_dataset(series: pd.Series) -> data:
    multi_index = series.index
    if not isinstance(multi_index, pd.MultiIndex):
        raise TypeError("series.index must be a MultiIndex")

    time_level = multi_index.get_level_values(-1)
    if not pd.api.types.is_integer_dtype(time_level):
        raise TypeError("last index level must be integer")

    index = np.ascontiguousarray(
        np.column_stack((*multi_index.codes[:-1], time_level.to_numpy(dtype=np.int64))),
        dtype=np.int64,
    )
    count = np.ascontiguousarray(series.to_numpy(dtype=np.float64))
    shape = np.max(index, axis=0) + 1

    return index, count, shape
