import pandas as pd
from pathlib import Path

from . import wikipedia  # noqa


def load_wiki(path: str | Path, day_of_week: bool) -> pd.Series:
    # load csv
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["timestamp"].astype(str), format="%Y%m%d%H")

    # calc time
    start = df["date"].min()
    df["time"] = (df["date"] - start) // pd.Timedelta(days=1)

    if day_of_week:
        df["day_of_week"] = df["date"].dt.dayofweek.astype(int)
        series = df.set_index(["project", "article", "access", "day_of_week", "time"])["views"]
        series.attrs["start_date"] = start
        series.attrs["time_freq"] = "D"
        return series

    series = df.set_index(["project", "article", "access", "time"])["views"]
    series.attrs["start_date"] = start
    series.attrs["time_freq"] = "D"

    return series
