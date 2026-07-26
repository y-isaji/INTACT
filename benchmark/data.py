"""Dataset loading and conversion to a time-by-feature matrix."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MatrixData:
    values: np.ndarray  # (time, feature)
    time: pd.Index
    features: tuple[str, ...]
    source: str
    # Integer coordinates for each matrix column. CountLV uses these as
    # separate tensor modes instead of one flattened categorical feature mode.
    feature_modes: tuple[str, ...] | None = None
    feature_coordinates: np.ndarray | None = None  # (feature, mode)
    seasonality: np.ndarray | None = None
    seasonality_name: str | None = None


def load_matrix(path: str | Path) -> MatrixData:
    target = Path(path)
    frame = pd.read_csv(target)
    columns = set(frame.columns)
    if {"timestamp", "views", "project", "article", "access"} <= columns:
        return _load_wikipedia(frame, target)
    if {"date", "value", "keyword", "region"} <= columns:
        return _load_google(frame, target)
    return _load_generic(frame, target)


def _pivot(
    frame: pd.DataFrame,
    time_column: str,
    feature_columns: list[str],
    value_column: str,
    source: Path,
    mode_columns: list[str] | None = None,
) -> MatrixData:
    if frame[value_column].dropna().lt(0).any():
        raise ValueError("benchmark accepts non-negative count data only")
    labels = frame[feature_columns].astype(str).agg("/".join, axis=1)
    work = frame.assign(_feature=labels)
    duplicated = work.duplicated([time_column, "_feature"], keep=False)
    if duplicated.any():
        work = (
            work.groupby([time_column, *feature_columns], as_index=False)[value_column]
            .sum(min_count=1)
        )
        work["_feature"] = work[feature_columns].astype(str).agg("/".join, axis=1)
    matrix = work.pivot(index=time_column, columns="_feature", values=value_column)
    matrix = matrix.sort_index()
    mode_columns = mode_columns or feature_columns
    coordinate_rows = (
        work[["_feature", *mode_columns]]
        .drop_duplicates("_feature")
        .set_index("_feature")
        .reindex(matrix.columns)
    )
    coordinates = np.column_stack(
        [pd.Categorical(coordinate_rows[column]).codes for column in mode_columns]
    ).astype(np.int64, copy=False)
    return MatrixData(
        values=matrix.to_numpy(dtype=np.float64),
        time=matrix.index,
        features=tuple(str(column) for column in matrix.columns),
        source=str(source),
        feature_modes=tuple(mode_columns),
        feature_coordinates=coordinates,
    )


def _load_wikipedia(frame: pd.DataFrame, source: Path) -> MatrixData:
    frame = frame.copy()
    frame["time"] = pd.to_datetime(
        frame["timestamp"].astype(str), format="%Y%m%d%H"
    )
    data = _pivot(
        frame,
        "time",
        ["project", "article", "access"],
        "views",
        source,
        # Keep the CountLV mode order as article, language, access while
        # retaining the existing project/article/access feature labels.
        mode_columns=["article", "project", "access"],
    )
    dates = pd.DatetimeIndex(data.time)
    return replace(
        data,
        seasonality=dates.dayofweek.to_numpy(dtype=np.int64),
        seasonality_name="day_of_week",
    )


def _load_google(frame: pd.DataFrame, source: Path) -> MatrixData:
    frame = frame.copy()
    frame["time"] = pd.to_datetime(frame["date"])
    start, end = pd.Timestamp("2010-01-01"), pd.Timestamp("2019-12-31")
    frame = frame.loc[frame["time"].between(start, end)]
    data = _pivot(
        frame,
        "time",
        ["keyword", "region"],
        "value",
        source,
        mode_columns=["keyword", "region"],
    )
    dates = pd.DatetimeIndex(data.time)
    return replace(
        data,
        seasonality=dates.isocalendar().week.to_numpy(dtype=np.int64) - 1,
        seasonality_name="week_of_year",
    )


def _load_generic(frame: pd.DataFrame, source: Path) -> MatrixData:
    if frame.shape[1] < 2:
        raise ValueError("generic CSV needs a time column and at least one feature")
    time_column = frame.columns[0]
    values = frame.iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
    finite = values.to_numpy(dtype=float)
    if np.any(finite[np.isfinite(finite)] < 0):
        raise ValueError("benchmark accepts non-negative count data only")
    return MatrixData(
        values=finite,
        time=pd.Index(frame[time_column], name=str(time_column)),
        features=tuple(str(column) for column in values.columns),
        source=str(source),
        feature_modes=("feature",),
        feature_coordinates=np.arange(values.shape[1], dtype=np.int64)[:, None],
    )
