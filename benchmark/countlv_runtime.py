"""Shared CountLV data preparation and optimizer runtime helpers."""

from __future__ import annotations

from dataclasses import dataclass
from types import ModuleType
from typing import Any

import numpy as np


COUNTLV_MODELS = {"pomodel", "nbmodel"}

DEFAULT_COUNTLV_PARAMS: dict[str, dict[str, Any]] = {
    "pomodel": {
        "c_rank": 10,
        "z_rank": 10,
        "lamb": 10.0,
        "warmup_eta_0": 0.5,
        "eta_0": 0.5,
        "warmup_decay": 500.0,
        "decay": 200.0,
        "warmup": 100,
        "iteration": 1000,
        "frac": 0.1,
    },
    "nbmodel": {
        "c_rank": 10,
        "z_rank": 10,
        "r_rank": 10,
        "rtake": 2,
        "lamb": 10.0,
        "warmup_eta_0": 0.5,
        "eta_0": 0.5,
        "warmup_decay": 500.0,
        "decay": 200.0,
        "warmup": 100,
        "iteration": 1000,
        "frac": 0.1,
    },
}


CountLVData = tuple[np.ndarray, np.ndarray, np.ndarray]


@dataclass(frozen=True)
class PreparedCountLVData:
    """CountLV tensors plus the coordinates needed to restore matrix output."""

    full_data: CountLVData
    train_data: CountLVData
    feature_coordinates: np.ndarray
    mode_count: int
    values_shape: tuple[int, int]

    def restore_prediction(self, vector: np.ndarray) -> np.ndarray:
        prediction = np.full(self.values_shape, np.nan)
        feature_lookup = {
            tuple(int(value) for value in coordinates): feature
            for feature, coordinates in enumerate(self.feature_coordinates)
        }
        for row, value in zip(self.full_data[0], vector):
            feature = feature_lookup[
                tuple(int(value) for value in row[: self.mode_count])
            ]
            prediction[int(row[-1]), feature] = value
        return prediction


@dataclass
class CountLVState:
    """Mutable optimizer state used by the regular and diagnostic runners."""

    name: str
    module: ModuleType
    model: Any
    buffer: Any
    rng: np.random.Generator


def validate_countlv_params(name: str, params: dict[str, Any]) -> None:
    if name not in COUNTLV_MODELS:
        raise ValueError(f"unsupported CountLV model: {name}")
    required = {
        "c_rank",
        "z_rank",
        "lamb",
        "eta_0",
        "decay",
        "warmup",
        "iteration",
        "frac",
    }
    if name == "nbmodel":
        required |= {"r_rank", "rtake"}
    missing = sorted(required - params.keys())
    if missing:
        raise ValueError(f"{name} parameters are missing: {', '.join(missing)}")

    integer_positive = ["c_rank", "z_rank"]
    if name == "nbmodel":
        integer_positive += ["r_rank", "rtake"]
    for key in integer_positive:
        if int(params[key]) <= 0:
            raise ValueError(f"{name}.{key} must be positive")
    for key in ("warmup", "iteration"):
        if int(params[key]) < 0:
            raise ValueError(f"{name}.{key} must be non-negative")
    for key in ("lamb", "eta_0", "decay"):
        if float(params[key]) <= 0:
            raise ValueError(f"{name}.{key} must be positive")
    for key in ("warmup_eta_0", "warmup_decay"):
        if key in params and float(params[key]) <= 0:
            raise ValueError(f"{name}.{key} must be positive")
    frac = float(params["frac"])
    if not 0 < frac <= 1:
        raise ValueError(f"{name}.frac must be in (0, 1]")


def merged_countlv_params(name: str, overrides: dict[str, Any]) -> dict[str, Any]:
    if name not in COUNTLV_MODELS:
        raise ValueError(f"diagnostic modes only support pomodel/nbmodel: {name}")
    params = {**DEFAULT_COUNTLV_PARAMS[name], **overrides}
    validate_countlv_params(name, params)
    return params


def prepare_countlv_data(
    values: np.ndarray,
    train_observed: np.ndarray,
    seasonality: np.ndarray | None,
    feature_coordinates: np.ndarray | None,
) -> PreparedCountLVData:
    """Convert a time-by-feature matrix into CountLV's sparse tensor format."""

    import pandas as pd

    import intact

    values = np.asarray(values, dtype=np.float64)
    train_observed = np.asarray(train_observed, dtype=bool)
    if values.ndim != 2:
        raise ValueError("values must have shape (time, feature)")
    if train_observed.shape != values.shape:
        raise ValueError("train_observed must match values")
    if np.any(train_observed & ~np.isfinite(values)):
        raise ValueError("train_observed cannot include non-finite values")

    time_count, feature_count = values.shape
    if time_count == 0 or feature_count == 0:
        raise ValueError("CountLV data must have non-empty time and feature axes")
    if feature_coordinates is None:
        coordinates = np.arange(feature_count, dtype=np.int64)[:, None]
    else:
        coordinates = np.asarray(feature_coordinates, dtype=np.int64)
        if coordinates.ndim != 2 or coordinates.shape[0] != feature_count:
            raise ValueError(
                "feature_coordinates must have shape (feature_count, mode_count)"
            )
        if np.any(coordinates < 0):
            raise ValueError("feature_coordinates must be non-negative")
        # A feature subset may retain category codes from the full dataset.
        # CountLV/pandas codes are local to this run, so make every mode dense.
        coordinates = np.column_stack(
            [
                np.unique(coordinates[:, mode], return_inverse=True)[1]
                for mode in range(coordinates.shape[1])
            ]
        ).astype(np.int64, copy=False)

    mode_count = coordinates.shape[1]
    feature_modes = np.repeat(coordinates, time_count, axis=0)
    time_index = np.tile(np.arange(time_count), feature_count)
    if seasonality is None:
        full_index = pd.MultiIndex.from_arrays(
            [*feature_modes.T, time_index],
            names=[*[f"mode_{i}" for i in range(mode_count)], "time"],
        )
    else:
        seasonality = np.asarray(seasonality, dtype=np.int64)
        if seasonality.shape != (time_count,):
            raise ValueError("seasonality must have shape (time,)")
        if np.any(seasonality < 0):
            raise ValueError("seasonality values must be non-negative integers")
        full_index = pd.MultiIndex.from_arrays(
            [
                *feature_modes.T,
                np.tile(seasonality, feature_count),
                time_index,
            ],
            names=[
                *[f"mode_{i}" for i in range(mode_count)],
                "seasonality",
                "time",
            ],
        )

    full_series = pd.Series(values.T.reshape(-1), index=full_index)
    finite = np.isfinite(full_series.to_numpy())
    full_series = full_series.loc[finite]
    visible = train_observed.T.reshape(-1)[finite]
    train_series = full_series.loc[visible]
    if full_series.empty:
        raise ValueError("CountLV data has no finite observations")
    if train_series.empty:
        raise ValueError("CountLV training data has no observations")

    full_data = _jit_data(intact.to_dataset(full_series))
    train_raw = _jit_data(intact.to_dataset(train_series))
    train_data = (train_raw[0], train_raw[1], full_data[2])
    return PreparedCountLVData(
        full_data=full_data,
        train_data=train_data,
        feature_coordinates=coordinates,
        mode_count=mode_count,
        values_shape=(time_count, feature_count),
    )


def initialize_countlv(
    name: str,
    data: CountLVData,
    params: dict[str, Any],
    seed: int,
    threads: int,
) -> CountLVState:
    import numba

    import intact

    validate_countlv_params(name, params)
    if threads <= 0:
        raise ValueError("threads must be positive")
    numba.set_num_threads(threads)
    rng = np.random.default_rng(seed)
    module = intact.pomodel if name == "pomodel" else intact.nbmodel
    if name == "pomodel":
        model = module.randinit(
            data,
            c_rank=int(params["c_rank"]),
            z_rank=int(params["z_rank"]),
            lamb=float(params["lamb"]),
            rng=rng,
        )
    else:
        mode_count = len(data[2]) - 1
        if int(params["rtake"]) > mode_count:
            raise ValueError(
                f"nbmodel.rtake={params['rtake']} exceeds the "
                f"{mode_count} non-time tensor modes"
            )
        model = module.randinit(
            data,
            c_rank=int(params["c_rank"]),
            z_rank=int(params["z_rank"]),
            r_rank=int(params["r_rank"]),
            rtake=int(params.get("rtake", 2)),
            lamb=float(params["lamb"]),
            rng=rng,
        )
    return CountLVState(
        name=name,
        module=module,
        model=model,
        buffer=module.makebuffer(model, thread=threads),
        rng=rng,
    )


def countlv_eta(params: dict[str, Any], phase: str, phase_index: int) -> float:
    if phase == "warmup":
        eta_0 = float(params.get("warmup_eta_0", params["eta_0"]))
        decay = float(params.get("warmup_decay", params["decay"]))
    elif phase == "iteration":
        eta_0 = float(params["eta_0"])
        decay = float(params["decay"])
    else:
        raise ValueError(f"unknown CountLV optimizer phase: {phase}")
    return eta_0 * decay / (phase_index + decay)


def advance_countlv(
    state: CountLVState,
    data: CountLVData,
    params: dict[str, Any],
    phase: str,
    phase_index: int,
) -> float:
    """Run one optimizer step and return its learning rate."""

    eta = countlv_eta(params, phase, phase_index)
    apply_countlv_step(state, data, params, phase, eta)
    return eta


def apply_countlv_step(
    state: CountLVState,
    data: CountLVData,
    params: dict[str, Any],
    phase: str,
    eta: float,
) -> None:
    """Apply one CountLV step with a precomputed learning rate."""

    function = state.module.warmup if phase == "warmup" else state.module.iter
    state.model = function(
        data,
        state.model,
        frac=float(params.get("frac", 0.1)),
        eta=eta,
        rng=state.rng,
        buffer=state.buffer,
    )


def reconstruct_countlv(
    state: CountLVState, data: CountLVData
) -> tuple[np.ndarray, np.ndarray | None]:
    reconstructed = state.module.reconst(data, state.model)
    if state.name == "nbmodel":
        mean, dispersion = reconstructed
        return np.asarray(mean), np.asarray(dispersion)
    return np.asarray(reconstructed), None


def _jit_data(
    value: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> CountLVData:
    index, count, shape = value
    index = np.ascontiguousarray(index, dtype=np.int64)
    count = np.ascontiguousarray(count, dtype=np.float64)
    shape = np.ascontiguousarray(shape, dtype=np.int64)
    index.flags.writeable = False
    shape.flags.writeable = False
    return index, count, shape
