"""Model adapters with a common fit/impute interface."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from .countlv_runtime import (
    COUNTLV_MODELS,
    advance_countlv,
    initialize_countlv,
    prepare_countlv_data,
    reconstruct_countlv,
)


PYPOTS_MODELS = {
    "Mean",
    "Median",
    "Lerp",
    "LOCF",
    "TRMF",
    "DLinear",
    "SAITS",
    "ImputeFormer",
    "BRITS",
    "CSDI",
    "TimesNet",
    "PatchTST",
    "GRUD",
    "ModernTCN",
    "TimeMixerPP",
    "TimeLLM",
    "MOMENT",
}
# These models are evaluated with fixed contexts.  MOMENT uses its native
# 512-step pretraining context, while TimeLLM uses the 96-step context common
# in its published experiments so its prompt plus patches stays within GPT-2's
# token limit. ``context_length`` can be supplied in a model's params when a
# different, model-compatible context is required.
WINDOWED_PYPOTS_MODELS = {"TimeMixerPP", "TimeLLM", "MOMENT"}
DEFAULT_PYPOTS_CONTEXT_LENGTH = 512
DEFAULT_PYPOTS_CONTEXT_LENGTHS = {"TimeLLM": 96}


def _is_mps_device(device: str) -> bool:
    """Return whether a PyTorch device specification targets Apple MPS."""
    return str(device).split(":", 1)[0].lower() == "mps"


def _seed_torch(seed: int, device: str) -> None:
    """Seed CPU and only the CUDA device assigned to this worker.

    ``torch.manual_seed`` and ``torch.cuda.manual_seed_all`` initialize CUDA
    RNG state on every visible GPU. That makes every worker appear in
    ``nvidia-smi`` for every GPU, even when its model is placed on one GPU.
    """
    import torch

    # Seed the default CPU generator without touching CUDA generators.
    torch.random.default_generator.manual_seed(seed)
    if torch.cuda.is_available() and str(device).split(":", 1)[0].lower() == "cuda":
        with torch.cuda.device(torch.device(device)):
            torch.cuda.manual_seed(seed)


@dataclass(frozen=True)
class ModelResult:
    prediction: np.ndarray
    train_seconds: float
    impute_seconds: float
    trained_epochs: int | None = None
    best_epoch: int | None = None
    best_validation_score: float | None = None


@dataclass(frozen=True)
class Standardization:
    mean: np.ndarray
    scale: np.ndarray


def standardize_train(
    values: np.ndarray, train_observed: np.ndarray
) -> tuple[np.ndarray, Standardization]:
    count = train_observed.sum(axis=0)
    total = np.where(train_observed, values, 0).sum(axis=0)
    mean = np.divide(total, count, out=np.zeros(values.shape[1]), where=count > 0)
    centered = np.where(train_observed, values - mean, 0)
    variance = np.divide(
        np.square(centered).sum(axis=0),
        count,
        out=np.ones(values.shape[1]),
        where=count > 0,
    )
    scale = np.sqrt(variance)
    scale[(scale == 0) | ~np.isfinite(scale)] = 1
    normalized = (values - mean) / scale
    normalized[~np.isfinite(values)] = np.nan
    return normalized, Standardization(mean, scale)


def run_model(
    name: str,
    values: np.ndarray,
    train_observed: np.ndarray,
    params: dict[str, Any],
    seed: int,
    device: str,
    threads: int,
    seasonality: np.ndarray | None = None,
    validation_mask: np.ndarray | None = None,
    validation_objective: str = "MAE",
    *,
    feature_coordinates: np.ndarray | None = None,
) -> ModelResult:
    if name in PYPOTS_MODELS:
        return _run_pypots(
            name,
            values,
            train_observed,
            params,
            seed,
            device,
            validation_mask,
            validation_objective,
        )
    if name in COUNTLV_MODELS:
        return _run_countlv(
            name,
            values,
            train_observed,
            params,
            seed,
            threads,
            seasonality,
            feature_coordinates,
        )
    raise ValueError(f"unsupported model: {name}")


def _run_pypots(
    name: str,
    values: np.ndarray,
    train_observed: np.ndarray,
    params: dict[str, Any],
    seed: int,
    device: str,
    validation_mask: np.ndarray | None,
    validation_objective: str,
) -> ModelResult:
    import torch
    from pypots import imputation
    from pypots.nn.modules.loss import Criterion

    # MPS does not implement float64 tensors. Keep the higher precision used by
    # the validation metric on CPU/CUDA, but run that metric in float32 on MPS.
    validation_dtype = torch.float32 if _is_mps_device(device) else torch.float64

    class OriginalScaleValidationMetric(Criterion):
        """Evaluate a PyPOTS checkpoint using the benchmark objective."""

        def __init__(self, objective: str, mean: np.ndarray, scale: np.ndarray):
            super().__init__(lower_better=True)
            self.objective = objective
            self.register_buffer("mean", torch.as_tensor(mean, dtype=validation_dtype))
            self.register_buffer("scale", torch.as_tensor(scale, dtype=validation_dtype))

        def forward(self, logits, targets, masks=None):
            predicted = logits.to(validation_dtype) * self.scale + self.mean
            actual = targets.to(validation_dtype) * self.scale + self.mean
            masks = None if masks is None else masks.to(validation_dtype)
            mask = torch.ones_like(actual) if masks is None else masks
            count = mask.sum().clamp_min(1.0)
            if self.objective == "MAE":
                return (torch.abs(actual - predicted) * mask).sum() / count
            if self.objective == "RMSE":
                mse = (torch.square(actual - predicted) * mask).sum() / count
                return torch.sqrt(mse)
            if self.objective == "idiv":
                # Temporary numerical safeguard, matching benchmark.metrics.
                # 1e-128 underflows in float32, so use the dtype's smallest
                # positive normal value on MPS.
                minimum = max(1e-128, torch.finfo(validation_dtype).tiny)
                clipped = torch.clamp(predicted, min=minimum)
                positive_term = torch.where(
                    actual > 0,
                    actual * torch.log(actual / clipped),
                    torch.zeros_like(actual),
                )
                return ((positive_term - actual + clipped) * mask).sum() / count
            raise ValueError(f"unsupported validation objective: {self.objective}")

    _seed_torch(seed, device)

    normalized, stats = standardize_train(values, train_observed)
    missing = ~train_observed
    kwargs = dict(params)
    context_length = _pypots_context_length(name, kwargs)
    kwargs.pop("context_length", None)
    x, time_count, window_starts, window_length = _pypots_input(
        name, normalized, missing, context_length
    )
    # The benchmark uses fixed epochs. Old configs may still contain
    # ``patience`` from early-stopping runs, but it is intentionally ignored.
    kwargs.pop("patience", None)
    validation_set = None
    if validation_mask is not None and name not in {
        "Mean", "Median", "Lerp", "LOCF", "TRMF"
    }:
        if validation_mask.shape != values.shape or not validation_mask.any():
            raise ValueError("validation_mask must be non-empty and match values")
        validation_visible = train_observed | validation_mask
        validation_x_ori = normalized.astype(np.float32, copy=True)
        validation_x_ori[~validation_visible] = np.nan
        validation_x_ori = _window_array(
            validation_x_ori, window_starts, window_length, fill_value=np.nan
        )
        validation_set = {"X": x, "X_ori": validation_x_ori}
        kwargs["validation_metric"] = OriginalScaleValidationMetric(
            validation_objective, stats.mean, stats.scale
        )
    # CSDI computes its diffusion validation loss inside the model and does
    # not expose the common ``validation_metric`` constructor argument.
    if name == "CSDI":
        kwargs.pop("validation_metric", None)
    # Length-constrained models must be constructed for the fixed window,
    # rather than for the original dataset length.
    n_steps = window_length
    n_features = values.shape[1]
    cls = getattr(imputation, name)
    if name in {"Mean", "Median", "Lerp"}:
        model = cls()
    elif name == "LOCF":
        model = cls(device=device, **kwargs)
    elif name == "TRMF":
        model = cls(**kwargs)
    else:
        model = cls(
            n_steps=n_steps,
            n_features=n_features,
            device=device,
            **kwargs,
        )

    started = time.perf_counter()
    if name == "TRMF":
        model.fit({"X": x})
    elif name not in {"Mean", "Median", "Lerp", "LOCF"}:
        model.fit({"X": x}, val_set=validation_set)
    train_seconds = time.perf_counter() - started
    started = time.perf_counter()
    result = np.asarray(model.impute({"X": x}), dtype=np.float64)
    if name == "TRMF":
        prediction = result.reshape(-1, result.shape[-1])[:time_count]
    elif name == "CSDI" and result.ndim == 4:
        # CSDI returns [n_samples, n_sampling_times, n_steps, n_features].
        # The benchmark requests the default single imputation sample.
        if result.shape[1] != 1:
            raise ValueError(
                "CSDI returned multiple samples; expected one imputation sample"
            )
        prediction = result[0, 0]
    else:
        if result.ndim == 2:
            result = result[None, :, :]
        prediction = _restore_windows(
            result, window_starts, time_count, window_length
        )
    prediction = prediction * stats.scale + stats.mean
    return ModelResult(
        prediction=prediction,
        train_seconds=train_seconds,
        impute_seconds=time.perf_counter() - started,
        trained_epochs=(
            int(kwargs["epochs"])
            if name not in {"Mean", "Median", "Lerp", "LOCF", "TRMF"}
            and "epochs" in kwargs
            else None
        ),
        best_epoch=(
            int(model.best_epoch)
            if validation_set is not None and hasattr(model, "best_epoch")
            else None
        ),
        best_validation_score=(
            float(model.best_loss)
            if validation_set is not None and hasattr(model, "best_loss")
            else None
        ),
    )


def _pypots_context_length(name: str, params: dict[str, Any]) -> int | None:
    """Return a fixed context suitable for models with length constraints."""
    if name not in WINDOWED_PYPOTS_MODELS:
        return None

    context = int(
        params.get(
            "context_length",
            DEFAULT_PYPOTS_CONTEXT_LENGTHS.get(name, DEFAULT_PYPOTS_CONTEXT_LENGTH),
        )
    )
    if context <= 0:
        raise ValueError("context_length must be a positive integer")

    if name == "TimeMixerPP":
        window = int(params.get("downsampling_window", 2))
        layers = int(params.get("downsampling_layers", 3))
        if window <= 0 or layers < 0:
            raise ValueError(
                "downsampling_window must be positive and downsampling_layers non-negative"
            )
        minimum = window**layers
        # TimeMixer++'s channel mixer requires this lower-resolution length.
        context = max(context, minimum)
        context = math.ceil(context / minimum) * minimum
    elif name in {"TimeLLM", "MOMENT"}:
        patch_size = int(params.get("patch_size", 16 if name == "TimeLLM" else 8))
        if patch_size <= 0:
            raise ValueError("patch_size must be a positive integer")
        context = max(context, patch_size + 1 if name == "TimeLLM" else patch_size)
        context = math.ceil(context / patch_size) * patch_size
    return context


def _window_starts(time_count: int, context_length: int) -> tuple[int, ...]:
    if time_count <= context_length:
        return (0,)
    stride = max(1, context_length // 2)
    starts = list(range(0, time_count - context_length + 1, stride))
    final = time_count - context_length
    if starts[-1] != final:
        starts.append(final)
    return tuple(starts)


def _window_array(
    values: np.ndarray,
    starts: tuple[int, ...],
    context_length: int,
    *,
    fill_value: float | bool,
) -> np.ndarray:
    """Split a time-by-feature array into fixed-length, padded windows."""
    time_count, feature_count = values.shape
    result = np.full(
        (len(starts), context_length, feature_count),
        fill_value,
        dtype=values.dtype,
    )
    for index, start in enumerate(starts):
        stop = min(start + context_length, time_count)
        result[index, : stop - start] = values[start:stop]
    return result


def _restore_windows(
    windows: np.ndarray,
    starts: tuple[int, ...],
    time_count: int,
    context_length: int,
) -> np.ndarray:
    """Average overlapping window predictions back onto the original axis."""
    if windows.ndim != 3 or windows.shape[0] != len(starts):
        raise ValueError("model output does not match the windowed input")
    feature_count = windows.shape[2]
    prediction = np.zeros((time_count, feature_count), dtype=np.float64)
    counts = np.zeros(time_count, dtype=np.float64)
    for window, start in zip(windows, starts):
        stop = min(start + context_length, time_count)
        length = stop - start
        prediction[start:stop] += window[:length]
        counts[start:stop] += 1
    if np.any(counts == 0):
        raise ValueError("windowing left part of the time axis uncovered")
    return prediction / counts[:, None]


def _pypots_input(
    name: str,
    values: np.ndarray,
    missing: np.ndarray,
    context_length: int | None = None,
) -> tuple[np.ndarray, int, tuple[int, ...], int]:
    x = values.astype(np.float32, copy=True)
    x[missing] = np.nan
    if name != "TRMF":
        if context_length is None:
            return x[None, :, :], values.shape[0], (0,), values.shape[0]
        starts = _window_starts(values.shape[0], context_length)
        windowed = _window_array(x, starts, context_length, fill_value=np.nan)
        windowed_missing = _window_array(
            missing, starts, context_length, fill_value=True
        )
        windowed[windowed_missing] = np.nan
        return windowed, values.shape[0], starts, context_length
    time_count, feature_count = x.shape
    window = max(1, min(100, math.ceil(time_count / 2)))
    count = math.ceil(time_count / window)
    padded = np.full((count * window, feature_count), np.nan, dtype=np.float32)
    padded[:time_count] = x
    return padded.reshape(count, window, feature_count), time_count, (0,), window


def _run_countlv(
    name: str,
    values: np.ndarray,
    train_observed: np.ndarray,
    params: dict[str, Any],
    seed: int,
    threads: int,
    seasonality: np.ndarray | None,
    feature_coordinates: np.ndarray | None,
) -> ModelResult:
    prepared = prepare_countlv_data(
        values, train_observed, seasonality, feature_coordinates
    )
    started = time.perf_counter()
    state = initialize_countlv(
        name, prepared.train_data, params, seed, threads
    )
    for index in range(int(params["warmup"])):
        advance_countlv(state, prepared.train_data, params, "warmup", index)
    for index in range(int(params["iteration"])):
        advance_countlv(state, prepared.train_data, params, "iteration", index)
    state.model = state.module.normalize(state.model)
    train_seconds = time.perf_counter() - started

    started = time.perf_counter()
    vector, _ = reconstruct_countlv(state, prepared.full_data)
    prediction = prepared.restore_prediction(vector)
    return ModelResult(
        prediction,
        train_seconds,
        time.perf_counter() - started,
    )
