"""Convergence and scalability measurements for CountLV on Wikipedia data."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import gammaln

from .config import ModelConfig, ROOT
from .countlv_runtime import (
    advance_countlv,
    countlv_eta,
    initialize_countlv,
    merged_countlv_params,
    prepare_countlv_data,
    reconstruct_countlv,
)
from .data import MatrixData, load_matrix
from .results import append_result, load_results


SCALABILITY_TIMING_POLICY = "module_iter_wall_mean_population_variance_v1"


@dataclass(frozen=True)
class ConvergenceConfig:
    dataset: str
    models: tuple[ModelConfig, ...]
    output: Path
    seeds: tuple[int, ...]
    threads: int
    checkpoints: tuple[int, ...] | None


@dataclass(frozen=True)
class ScalabilityConfig:
    dataset: str
    models: tuple[ModelConfig, ...]
    output: Path
    seeds: tuple[int, ...]
    thread_counts: tuple[int, ...]
    feature_counts: tuple[int, ...]
    fixed_time_points: int | None
    time_points: tuple[int, ...]
    fixed_feature_count: int | None
    time_start: int


def _resolve_path(value: str | Path) -> Path:
    target = Path(str(value))
    if not target.is_absolute():
        target = (ROOT / target).resolve()
    return target


def _parse_positive_ints(
    raw: dict[str, Any], key: str, default: tuple[int, ...]
) -> tuple[int, ...]:
    values = tuple(int(value) for value in raw.get(key, default))
    if not values or any(value <= 0 for value in values):
        raise ValueError(f"'{key}' must be a non-empty array of positive integers")
    if len(set(values)) != len(values):
        raise ValueError(f"'{key}' must not contain duplicates")
    return values


def _parse_seeds(raw: dict[str, Any]) -> tuple[int, ...]:
    seeds = tuple(int(value) for value in raw.get("seeds", (0,)))
    if not seeds:
        raise ValueError("'seeds' must not be empty")
    if len(set(seeds)) != len(seeds):
        raise ValueError("'seeds' must not contain duplicates")
    return seeds


def _parse_countlv_models(
    raw: dict[str, Any],
    default_overrides: dict[str, Any] | None = None,
) -> tuple[ModelConfig, ...]:
    models: list[ModelConfig] = []
    for item in raw.get("models", ("pomodel", "nbmodel")):
        if isinstance(item, str):
            name, overrides = item, {}
        elif isinstance(item, dict) and item.get("name"):
            name = str(item["name"])
            overrides = dict(item.get("params", {}))
        else:
            raise ValueError("each model must be a name or an object with 'name'")
        if default_overrides is not None:
            overrides = {**default_overrides, **overrides}
        models.append(ModelConfig(name, merged_countlv_params(name, overrides)))
    if not models:
        raise ValueError("'models' must not be empty")
    if len({model.name for model in models}) != len(models):
        raise ValueError("'models' must not contain duplicate model names")
    return tuple(models)


def _load_raw_config(path: str | Path, expected_mode: str) -> dict[str, Any]:
    raw = json.loads(Path(path).resolve().read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("diagnostic JSON must contain an object")
    configured_mode = raw.get("mode")
    if configured_mode is not None and configured_mode != expected_mode:
        raise ValueError(
            f"configuration mode is {configured_mode!r}, expected {expected_mode!r}"
        )
    if "dataset" not in raw:
        raise ValueError("diagnostic JSON requires 'dataset'")
    return raw


def load_convergence_config(path: str | Path) -> ConvergenceConfig:
    raw = _load_raw_config(path, "convergence")
    checkpoints_raw = raw.get("checkpoints")
    checkpoints = None
    if checkpoints_raw is not None:
        checkpoints = tuple(int(value) for value in checkpoints_raw)
        if any(value < 0 for value in checkpoints):
            raise ValueError("'checkpoints' must contain non-negative integers")
        if len(set(checkpoints)) != len(checkpoints):
            raise ValueError("'checkpoints' must not contain duplicates")
    threads = int(raw.get("threads", 1))
    if threads <= 0:
        raise ValueError("'threads' must be positive")
    return ConvergenceConfig(
        dataset=str(_resolve_path(raw["dataset"])),
        models=_parse_countlv_models(raw),
        output=_resolve_path(
            raw.get(
                "output",
                "outputs/countlv-diagnostics/convergence.json",
            )
        ),
        seeds=_parse_seeds(raw),
        threads=threads,
        checkpoints=checkpoints,
    )


def load_scalability_config(path: str | Path) -> ScalabilityConfig:
    raw = _load_raw_config(path, "scalability")
    feature_scaling = raw.get("feature_scaling", {})
    time_scaling = raw.get("time_scaling", {})
    if not isinstance(feature_scaling, dict) or not isinstance(time_scaling, dict):
        raise ValueError(
            "'feature_scaling' and 'time_scaling' must contain objects"
        )

    fixed_time = feature_scaling.get("fixed_time_points")
    fixed_features = time_scaling.get("fixed_feature_count")
    fixed_time = None if fixed_time is None else int(fixed_time)
    fixed_features = None if fixed_features is None else int(fixed_features)
    if fixed_time is not None and fixed_time <= 0:
        raise ValueError("'fixed_time_points' must be positive")
    if fixed_features is not None and fixed_features <= 0:
        raise ValueError("'fixed_feature_count' must be positive")
    time_start = int(raw.get("time_start", 0))
    if time_start < 0:
        raise ValueError("'time_start' must be non-negative")

    return ScalabilityConfig(
        dataset=str(_resolve_path(raw["dataset"])),
        models=_parse_countlv_models(
            raw,
            # Scalability measures the distribution of individual ``iter``
            # calls. One hundred calls gives a useful timing sample without
            # inheriting the much longer convergence-mode default.
            default_overrides={"warmup": 5, "iteration": 100},
        ),
        output=_resolve_path(
            raw.get(
                "output",
                "outputs/countlv-diagnostics/scalability.json",
            )
        ),
        seeds=_parse_seeds(raw),
        thread_counts=_parse_positive_ints(
            raw, "thread_counts", (1, 2, 4, 8)
        ),
        feature_counts=_parse_positive_ints(
            feature_scaling,
            "feature_counts",
            (16, 32, 47, 63, 78, 94, 109, 125, 140, 156),
        ),
        fixed_time_points=fixed_time,
        time_points=_parse_positive_ints(
            time_scaling,
            "time_points",
            (90, 283, 476, 669, 862, 1054, 1247, 1440, 1633, 1826),
        ),
        fixed_feature_count=fixed_features,
        time_start=time_start,
    )


def _load_wikipedia(path: str) -> MatrixData:
    data = load_matrix(path)
    modes = set(data.feature_modes or ())
    if not {"article", "project", "access"} <= modes:
        raise ValueError(
            "CountLV diagnostic modes require Wikipedia data with "
            "article/project/access columns"
        )
    return data


def _run_id(payload: dict[str, Any]) -> str:
    stable = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(stable.encode()).hexdigest()[:20]


def _error_payload(error: BaseException) -> dict[str, str]:
    return {
        "type": type(error).__name__,
        "message": str(error),
        "traceback": "".join(
            traceback.format_exception(type(error), error, error.__traceback__)
        ),
    }


def _validate_output(path: Path, mode: str) -> set[str]:
    rows = load_results(path)
    if any(row.get("benchmark_mode") != mode for row in rows):
        raise ValueError(
            f"existing output contains records from another benchmark mode: {path}"
        )
    return {str(row.get("run_id")) for row in rows}


def _runtime_metadata() -> dict[str, Any]:
    import numba

    try:
        threading_layer = numba.threading_layer()
    except ValueError:
        threading_layer = None
    return {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "logical_cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "numba": numba.__version__,
        "numba_max_threads": int(numba.config.NUMBA_NUM_THREADS),
        "numba_threading_layer": threading_layer,
        "executable": sys.executable,
    }


def _checkpoint_steps(
    params: dict[str, Any], requested: tuple[int, ...] | None
) -> tuple[int, ...]:
    total = int(params["warmup"]) + int(params["iteration"])
    if requested is None:
        candidates = (0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)
        steps = {value for value in candidates if value <= total}
    else:
        if any(value > total for value in requested):
            raise ValueError(
                f"checkpoint exceeds configured optimizer steps ({total})"
            )
        steps = set(requested)
    steps.update((0, total))
    return tuple(sorted(steps))


def _safe_float(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def _checkpoint_metrics(
    name: str,
    actual: np.ndarray,
    mean: np.ndarray,
    dispersion: np.ndarray | None,
) -> dict[str, Any]:
    actual = np.asarray(actual, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    finite_prediction = np.isfinite(mean)
    result: dict[str, Any] = {
        "objective": (
            "poisson_mean_nll"
            if name == "pomodel"
            else "negative_binomial_mean_nll"
        ),
        "mean_nll": None,
        "RMSE": None,
        "MAE": None,
        "idiv": None,
        "finite_prediction_fraction": float(finite_prediction.mean()),
        "min_prediction": (
            _safe_float(np.min(mean[finite_prediction]))
            if finite_prediction.any()
            else None
        ),
        "max_prediction": (
            _safe_float(np.max(mean[finite_prediction]))
            if finite_prediction.any()
            else None
        ),
    }
    if not finite_prediction.all():
        return result

    tiny = 1e-128
    clipped_mean = np.maximum(mean, tiny)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        error = mean - actual
        result["RMSE"] = _safe_float(np.sqrt(np.mean(np.square(error))))
        result["MAE"] = _safe_float(np.mean(np.abs(error)))
        positive = actual > 0
        idiv = clipped_mean - actual
        idiv[positive] += actual[positive] * np.log(
            actual[positive] / clipped_mean[positive]
        )
        result["idiv"] = _safe_float(np.mean(idiv))
        if name == "pomodel":
            nll = clipped_mean - actual * np.log(clipped_mean) + gammaln(actual + 1)
        else:
            if dispersion is None:
                raise ValueError("nbmodel reconstruction did not return dispersion")
            dispersion = np.asarray(dispersion, dtype=np.float64)
            result["finite_dispersion_fraction"] = float(
                np.isfinite(dispersion).mean()
            )
            if not np.isfinite(dispersion).all():
                return result
            clipped_dispersion = np.maximum(dispersion, tiny)
            shape = 1.0 / clipped_dispersion
            nll = (
                -gammaln(actual + shape)
                + gammaln(shape)
                + gammaln(actual + 1)
                - actual * (np.log(clipped_dispersion) + np.log(clipped_mean))
                + (actual + shape) * np.log1p(clipped_dispersion * clipped_mean)
            )
            result["min_dispersion"] = _safe_float(np.min(dispersion))
            result["max_dispersion"] = _safe_float(np.max(dispersion))
        result["mean_nll"] = _safe_float(np.mean(nll))
    return result


def _measure_checkpoint(
    name: str,
    state: Any,
    train_data: Any,
    total_step: int,
    phase: str,
    phase_step: int,
    eta: float | None,
    warmup_seconds: float,
    iteration_seconds: float,
) -> dict[str, Any]:
    started = time.perf_counter()
    mean, dispersion = reconstruct_countlv(state, train_data)
    metrics = _checkpoint_metrics(name, train_data[1], mean, dispersion)
    return {
        "step": total_step,
        "phase": phase,
        "phase_step": phase_step,
        "eta": eta,
        "optimizer_seconds": warmup_seconds + iteration_seconds,
        "warmup_seconds": warmup_seconds,
        "iteration_seconds": iteration_seconds,
        "diagnostic_seconds": time.perf_counter() - started,
        **metrics,
    }


def _convergence_indicators(checkpoints: list[dict[str, Any]]) -> dict[str, Any]:
    finite = [
        (int(point["step"]), float(point["mean_nll"]))
        for point in checkpoints
        if point["mean_nll"] is not None
    ]
    if not finite:
        return {
            "all_checkpoints_finite": False,
            "nll_decreased": False,
            "best_step": None,
            "final_to_initial_ratio": None,
            "final_to_best_ratio": None,
        }
    initial = finite[0][1]
    final = finite[-1][1]
    best_step, best = min(finite, key=lambda item: item[1])
    return {
        "all_checkpoints_finite": len(finite) == len(checkpoints),
        "nll_decreased": final < initial,
        "best_step": best_step,
        "initial_mean_nll": initial,
        "final_mean_nll": final,
        "best_mean_nll": best,
        "final_to_initial_ratio": (
            _safe_float(final / initial) if initial != 0 else None
        ),
        "final_to_best_ratio": _safe_float(final / best) if best != 0 else None,
    }


def _preflight(name: str, prepared: Any, params: dict[str, Any], threads: int) -> None:
    """Compile and start Numba kernels once; this work is intentionally untimed."""

    state = initialize_countlv(name, prepared.train_data, params, 0, threads)
    if int(params["warmup"]) > 0:
        advance_countlv(state, prepared.train_data, params, "warmup", 0)
    if int(params["iteration"]) > 0:
        advance_countlv(state, prepared.train_data, params, "iteration", 0)
    reconstruct_countlv(state, prepared.train_data)


def run_convergence(config: ConvergenceConfig) -> tuple[int, int]:
    data = _load_wikipedia(config.dataset)
    observed = np.isfinite(data.values)
    prepared = prepare_countlv_data(
        data.values, observed, data.seasonality, data.feature_coordinates
    )
    existing = _validate_output(config.output, "convergence")
    written = skipped = 0
    preflight_done: set[tuple[str, int]] = set()

    for model in config.models:
        checkpoints = _checkpoint_steps(model.params, config.checkpoints)
        for seed in config.seeds:
            identity = {
                "benchmark_mode": "convergence",
                "dataset": str(Path(config.dataset).resolve()),
                "model": model.name,
                "seed": seed,
                "threads": config.threads,
                "params": model.params,
                "checkpoint_steps": list(checkpoints),
            }
            run_id = _run_id(identity)
            if run_id in existing:
                skipped += 1
                continue
            try:
                preflight_key = (model.name, config.threads)
                if preflight_key not in preflight_done:
                    _preflight(
                        model.name, prepared, model.params, config.threads
                    )
                    preflight_done.add(preflight_key)

                setup_started = time.perf_counter()
                state = initialize_countlv(
                    model.name,
                    prepared.train_data,
                    model.params,
                    seed,
                    config.threads,
                )
                setup_seconds = time.perf_counter() - setup_started
                points = [
                    _measure_checkpoint(
                        model.name,
                        state,
                        prepared.train_data,
                        0,
                        "initialization",
                        0,
                        None,
                        0.0,
                        0.0,
                    )
                ]
                checkpoint_set = set(checkpoints)
                warmup_count = int(model.params["warmup"])
                total = warmup_count + int(model.params["iteration"])
                warmup_seconds = iteration_seconds = 0.0
                for total_index in range(total):
                    if total_index < warmup_count:
                        phase = "warmup"
                        phase_index = total_index
                    else:
                        phase = "iteration"
                        phase_index = total_index - warmup_count
                    started = time.perf_counter()
                    eta = advance_countlv(
                        state,
                        prepared.train_data,
                        model.params,
                        phase,
                        phase_index,
                    )
                    elapsed = time.perf_counter() - started
                    if phase == "warmup":
                        warmup_seconds += elapsed
                    else:
                        iteration_seconds += elapsed
                    completed = total_index + 1
                    if completed in checkpoint_set:
                        points.append(
                            _measure_checkpoint(
                                model.name,
                                state,
                                prepared.train_data,
                                completed,
                                phase,
                                phase_index + 1,
                                eta,
                                warmup_seconds,
                                iteration_seconds,
                            )
                        )

                row = {
                    "schema_version": 1,
                    "run_id": run_id,
                    "status": "success",
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    **identity,
                    "data": {
                        "time_points": int(data.values.shape[0]),
                        "feature_count": int(data.values.shape[1]),
                        "observed_count": int(observed.sum()),
                    },
                    "timing": {
                        "setup_seconds": setup_seconds,
                        "warmup_seconds": warmup_seconds,
                        "iteration_seconds": iteration_seconds,
                        "optimizer_seconds": warmup_seconds + iteration_seconds,
                    },
                    "jit_preflight_excluded": True,
                    "runtime": _runtime_metadata(),
                    "checkpoints": points,
                    "convergence_indicators": _convergence_indicators(points),
                }
                initial_nll = points[0]["mean_nll"]
                final_nll = points[-1]["mean_nll"]
                initial_text = (
                    "non-finite"
                    if initial_nll is None
                    else f"{initial_nll:.6g}"
                )
                final_text = (
                    "non-finite" if final_nll is None else f"{final_nll:.6g}"
                )
                message = (
                    f"convergence {model.name} seed={seed}: "
                    f"NLL {initial_text} -> {final_text}"
                )
            except Exception as error:
                row = {
                    "schema_version": 1,
                    "run_id": run_id,
                    "status": "failed",
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    **identity,
                    "error": _error_payload(error),
                }
                message = (
                    f"failed convergence {model.name} seed={seed}: "
                    f"{type(error).__name__}: {error}"
                )
            if append_result(config.output, row):
                existing.add(run_id)
                written += 1
                print(message)
            else:
                skipped += 1
    return written, skipped


def _scalability_cases(
    config: ScalabilityConfig, data: MatrixData
) -> list[dict[str, Any]]:
    available_time, available_features = data.values.shape
    fixed_time = config.fixed_time_points or available_time
    fixed_features = config.fixed_feature_count or available_features
    requested_time = [fixed_time, *config.time_points]
    requested_features = [fixed_features, *config.feature_counts]
    if config.time_start + max(requested_time) > available_time:
        raise ValueError(
            "requested time range exceeds Wikipedia data: "
            f"start={config.time_start}, max={max(requested_time)}, "
            f"available={available_time}"
        )
    if max(requested_features) > available_features:
        raise ValueError(
            "requested feature count exceeds Wikipedia data: "
            f"max={max(requested_features)}, available={available_features}"
        )
    return [
        {
            "scaling_axis": "feature_count",
            "scale_value": feature_count,
            "time_points": fixed_time,
            "feature_count": feature_count,
        }
        for feature_count in config.feature_counts
    ] + [
        {
            "scaling_axis": "time_points",
            "scale_value": time_points,
            "time_points": time_points,
            "feature_count": fixed_features,
        }
        for time_points in config.time_points
    ]


def _prepare_case(
    data: MatrixData, case: dict[str, Any], time_start: int
) -> tuple[Any, float]:
    time_end = time_start + int(case["time_points"])
    feature_end = int(case["feature_count"])
    values = data.values[time_start:time_end, :feature_end]
    seasonality = (
        None
        if data.seasonality is None
        else data.seasonality[time_start:time_end]
    )
    coordinates = (
        None
        if data.feature_coordinates is None
        else data.feature_coordinates[:feature_end]
    )
    started = time.perf_counter()
    prepared = prepare_countlv_data(
        values, np.isfinite(values), seasonality, coordinates
    )
    return prepared, time.perf_counter() - started


def _iteration_time_statistics(samples: list[float]) -> dict[str, Any]:
    """Summarize per-iteration seconds using population variance (ddof=0)."""

    values = np.asarray(samples, dtype=np.float64)
    count = len(values)
    if not count:
        return {
            "iteration_seconds": 0.0,
            "iteration_count": 0,
            "iteration_mean_seconds": None,
            "iteration_variance_seconds2": None,
            "iteration_std_seconds": None,
            "iteration_min_seconds": None,
            "iteration_max_seconds": None,
        }
    variance = float(np.var(values, ddof=0))
    return {
        "iteration_seconds": float(np.sum(values)),
        "iteration_count": count,
        "iteration_mean_seconds": float(np.mean(values)),
        "iteration_variance_seconds2": variance,
        "iteration_std_seconds": float(np.sqrt(variance)),
        "iteration_min_seconds": float(np.min(values)),
        "iteration_max_seconds": float(np.max(values)),
    }


def _measure_scalability_training(
    name: str,
    prepared: Any,
    params: dict[str, Any],
    seed: int,
    threads: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    state = initialize_countlv(name, prepared.train_data, params, seed, threads)
    setup_seconds = time.perf_counter() - started

    warmup_seconds = 0.0
    for index in range(int(params["warmup"])):
        started = time.perf_counter()
        advance_countlv(state, prepared.train_data, params, "warmup", index)
        warmup_seconds += time.perf_counter() - started

    iteration_samples: list[float] = []
    iteration_function = state.module.iter
    fraction = float(params.get("frac", 0.1))
    for index in range(int(params["iteration"])):
        # Compute the schedule outside the timed section so the measurement is
        # the wall-clock cost of one CountLV ``module.iter`` update.
        eta = countlv_eta(params, "iteration", index)
        started_ns = time.perf_counter_ns()
        state.model = iteration_function(
            prepared.train_data,
            state.model,
            frac=fraction,
            eta=eta,
            rng=state.rng,
            buffer=state.buffer,
        )
        iteration_samples.append(
            (time.perf_counter_ns() - started_ns) / 1_000_000_000
        )

    iteration_timing = _iteration_time_statistics(iteration_samples)
    iteration_seconds = iteration_timing["iteration_seconds"]
    optimizer_seconds = warmup_seconds + iteration_seconds
    optimizer_steps = int(params["warmup"]) + int(params["iteration"])
    return {
        "setup_seconds": setup_seconds,
        "warmup_seconds": warmup_seconds,
        **iteration_timing,
        "optimizer_seconds": optimizer_seconds,
        "measured_train_seconds": setup_seconds + optimizer_seconds,
        "seconds_per_optimizer_step": (
            optimizer_seconds / optimizer_steps if optimizer_steps else None
        ),
    }


def run_scalability(config: ScalabilityConfig) -> tuple[int, int]:
    data = _load_wikipedia(config.dataset)
    cases = _scalability_cases(config, data)
    prepared_cases = []
    for case in cases:
        prepared, preparation_seconds = _prepare_case(
            data, case, config.time_start
        )
        prepared_cases.append((case, prepared, preparation_seconds))

    existing = _validate_output(config.output, "scalability")
    written = skipped = 0
    preflight_done: set[tuple[str, int]] = set()
    for model in config.models:
        for threads in config.thread_counts:
            for case, prepared, preparation_seconds in prepared_cases:
                observed_count = int(len(prepared.train_data[1]))
                for seed in config.seeds:
                    identity = {
                        "benchmark_mode": "scalability",
                        "dataset": str(Path(config.dataset).resolve()),
                        "model": model.name,
                        "seed": seed,
                        "threads": threads,
                        "params": model.params,
                        "scaling_axis": case["scaling_axis"],
                        "scale_value": case["scale_value"],
                        "time_points": case["time_points"],
                        "feature_count": case["feature_count"],
                        "time_start": config.time_start,
                        "timing_policy": SCALABILITY_TIMING_POLICY,
                    }
                    run_id = _run_id(identity)
                    if run_id in existing:
                        skipped += 1
                        continue
                    try:
                        preflight_key = (model.name, threads)
                        if preflight_key not in preflight_done:
                            _preflight(
                                model.name, prepared, model.params, threads
                            )
                            preflight_done.add(preflight_key)
                        timing = _measure_scalability_training(
                            model.name,
                            prepared,
                            model.params,
                            seed,
                            threads,
                        )
                        optimizer_steps = int(model.params["warmup"]) + int(
                            model.params["iteration"]
                        )
                        timing["preparation_seconds"] = preparation_seconds
                        timing["nominal_iteration_observations_per_second"] = (
                            observed_count * timing["iteration_count"]
                            / timing["iteration_seconds"]
                            if timing["iteration_seconds"] > 0
                            else None
                        )
                        row = {
                            "schema_version": 1,
                            "run_id": run_id,
                            "status": "success",
                            "created_at": datetime.now(timezone.utc).isoformat(),
                            **identity,
                            "observed_count": observed_count,
                            "optimizer_steps": optimizer_steps,
                            "timing": timing,
                            "jit_preflight_excluded": True,
                            "runtime": _runtime_metadata(),
                            "selection_policy": {
                                "time": "contiguous range from time_start",
                                "features": "first feature_count matrix columns",
                            },
                        }
                        message = (
                            f"scalability {model.name} {case['scaling_axis']}="
                            f"{case['scale_value']} threads={threads} seed={seed}: "
                            f"iter mean={timing['iteration_mean_seconds']:.6g}s "
                            f"variance="
                            f"{timing['iteration_variance_seconds2']:.6g}s^2 "
                            f"n={timing['iteration_count']}"
                        )
                    except Exception as error:
                        row = {
                            "schema_version": 1,
                            "run_id": run_id,
                            "status": "failed",
                            "created_at": datetime.now(timezone.utc).isoformat(),
                            **identity,
                            "observed_count": observed_count,
                            "error": _error_payload(error),
                        }
                        message = (
                            f"failed scalability {model.name} "
                            f"{case['scaling_axis']}={case['scale_value']} "
                            f"threads={threads} seed={seed}: "
                            f"{type(error).__name__}: {error}"
                        )
                    if append_result(config.output, row):
                        existing.add(run_id)
                        written += 1
                        print(message)
                    else:
                        skipped += 1
    return written, skipped
