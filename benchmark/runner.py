"""End-to-end experiment orchestration."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import tempfile
import traceback
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .config import ExperimentConfig, load_model_space
from .data import load_matrix
from .masking import (
    VALIDATION_MASK_POLICY,
    generate_nested_feature_dropout_masks,
    split_feature_dropout_validation,
)
from .metrics import calculate_metrics
from .models import run_model
from .results import append_result, load_results
from .search import optimize


def _tuning_split_score(
    model_name: str,
    values: Any,
    train_observed: Any,
    validation: Any,
    params: dict[str, Any],
    seed: int,
    device: str,
    threads: int,
    seasonality: Any,
    feature_coordinates: Any,
    objective_name: str,
) -> float:
    """Evaluate one tuning split on one device in a worker process."""
    result = run_model(
        model_name,
        values,
        train_observed,
        params,
        seed,
        device,
        threads,
        seasonality,
        feature_coordinates=feature_coordinates,
        validation_mask=validation,
        validation_objective=objective_name,
    )
    score = calculate_metrics(values, result.prediction, validation)[objective_name]
    if score is None:
        raise ValueError(f"objective {objective_name} is undefined")
    return float(score)


def _evaluation_result(
    model_name: str,
    values: Any,
    train_observed: Any,
    test: Any,
    params: dict[str, Any],
    seed: int,
    device: str,
    threads: int,
    seasonality: Any,
    feature_coordinates: Any,
    validation_mask: Any,
    validation_objective: str,
) -> dict[str, Any]:
    """Run one evaluation job on one device in a worker process."""
    result = run_model(
        model_name,
        values,
        train_observed,
        params,
        seed,
        device,
        threads,
        seasonality,
        feature_coordinates=feature_coordinates,
        validation_mask=validation_mask,
        validation_objective=validation_objective,
    )
    return {
        "metrics": calculate_metrics(values, result.prediction, test),
        "train_seconds": result.train_seconds,
        "impute_seconds": result.impute_seconds,
        "trained_epochs": result.trained_epochs,
        "best_epoch": result.best_epoch,
        "best_validation_score": result.best_validation_score,
    }


def _run_id(payload: dict[str, Any]) -> str:
    stable = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(stable.encode()).hexdigest()[:20]


def _rate_key(rate: float) -> str:
    return f"{rate:.12g}"


def _mask_coverage_coordinates(data: Any) -> Any:
    """Return Wikipedia article/language coordinates used to stratify test masks."""
    if data.feature_modes is None or data.feature_coordinates is None:
        return None
    required_modes = ("article", "project")
    if not all(mode in data.feature_modes for mode in required_modes):
        return None
    indices = [data.feature_modes.index(mode) for mode in required_modes]
    return data.feature_coordinates[:, indices]


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _error_payload(error: BaseException) -> dict[str, str]:
    return {
        "type": type(error).__name__,
        "message": str(error),
        "traceback": "".join(
            traceback.format_exception(type(error), error, error.__traceback__)
        ),
    }


def _tuning_objective(model_name: str, default_objective: str) -> str:
    return default_objective


def _load_tuned_params(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not isinstance(value.get("params"), dict):
        raise ValueError("tuned-params JSON must contain an object field 'params'")
    if value.get("validation_mask_policy") != VALIDATION_MASK_POLICY:
        raise ValueError(
            "tuned-params JSON uses an incompatible validation mask policy; "
            "rerun tuning with a new tuned_params path"
        )
    return value


def _load_tuned_params_or_empty(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("tuned-params JSON must contain an object")
    return value


def _params_for(
    tuned: dict[str, Any],
    model_name: str,
    rate: float,
) -> dict[str, Any]:
    model_params = tuned["params"].get(model_name)
    if not isinstance(model_params, dict):
        raise ValueError(f"missing tuned parameters for model {model_name}")
    rate_params = model_params.get(_rate_key(rate))
    if not isinstance(rate_params, dict) or not isinstance(rate_params.get("params"), dict):
        raise ValueError(
            f"missing tuned parameters for model {model_name} at rate {rate:g}"
        )
    if rate_params.get("status", "success") != "success":
        raise ValueError(
            f"tuned parameters for model {model_name} at rate {rate:g} "
            f"are not successful"
        )
    if rate_params.get("checkpoint_selection") != "best_validation_epoch":
        raise ValueError(
            f"tuned parameters for model {model_name} at rate {rate:g} use an "
            "older checkpoint protocol; rerun the tune command"
        )
    if rate_params.get("validation_mask_policy") != VALIDATION_MASK_POLICY:
        raise ValueError(
            f"tuned parameters for model {model_name} at rate {rate:g} use an "
            "incompatible validation mask policy; rerun the tune command"
        )
    return dict(rate_params["params"])


def _selected_models(
    config: ExperimentConfig, model_names: Sequence[str] | None
) -> tuple[Any, ...]:
    """Return the configured models selected for one orchestration step."""
    if model_names is None:
        return config.models
    requested = tuple(model_names)
    by_name = {model.name: model for model in config.models}
    missing = [name for name in requested if name not in by_name]
    if missing:
        raise ValueError(
            "models not present in experiment configuration: "
            + ", ".join(missing)
        )
    return tuple(by_name[name] for name in requested)


def _create_device_executors(
    devices: Sequence[str],
) -> dict[str, ProcessPoolExecutor]:
    """Create one persistent worker process for each distinct device."""
    executors: dict[str, ProcessPoolExecutor] = {}
    try:
        for device in dict.fromkeys(devices):
            executors[device] = ProcessPoolExecutor(
                max_workers=1,
                mp_context=multiprocessing.get_context("spawn"),
            )
    except BaseException:
        for executor in executors.values():
            executor.shutdown()
        raise
    return executors


def _shutdown_device_executors(
    executors: dict[str, ProcessPoolExecutor] | None,
) -> None:
    if executors is not None:
        for executor in executors.values():
            executor.shutdown()


@contextmanager
def _device_executor_context(devices: Sequence[str] | None):
    executors = None if devices is None else _create_device_executors(devices)
    try:
        yield executors
    finally:
        _shutdown_device_executors(executors)


def tune_experiment(
    config: ExperimentConfig,
    output: str | Path,
    model_space_path: str | Path | None = None,
    model_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    data = load_matrix(config.dataset)
    coverage_coordinates = _mask_coverage_coordinates(data)
    spaces = load_model_space(model_space_path)
    output_path = Path(output)
    split_seeds = config.tuning_split_seeds
    if split_seeds is None:
        split_seed = config.tuning_split_seed
        split_seeds = (config.seeds[0] if split_seed is None else split_seed,)
    split_seeds = tuple(int(seed) for seed in split_seeds)
    selected_models = _selected_models(config, model_names)
    tuning_devices = config.tuning_devices
    if tuning_devices is not None and len(tuning_devices) != len(split_seeds):
        raise ValueError(
            "'tuning_devices' must have exactly one device per tuning_split_seed"
        )
    tuning_executors: dict[str, ProcessPoolExecutor] | None = None
    splits_by_rate: dict[float, list[Any]] = {
        rate: [] for rate in config.missing_rates
    }
    for split_seed in split_seeds:
        masks = generate_nested_feature_dropout_masks(
            data.values,
            config.missing_rates,
            config.feature_dropout_rate,
            split_seed,
            coverage_coordinates=coverage_coordinates,
        )
        for rate, test_mask in masks.items():
            splits_by_rate[rate].append(
                split_feature_dropout_validation(
                    data.values,
                    test_mask,
                    config.validation_rate,
                    split_seed,
                    config.feature_dropout_rate,
                )
            )
    payload = _load_tuned_params_or_empty(output_path)
    if payload and payload.get("validation_mask_policy") != VALIDATION_MASK_POLICY:
        raise ValueError(
            "existing tuned-params JSON uses an incompatible validation mask "
            "policy; use a new tuned_params path"
        )
    if not payload:
        payload = {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "dataset": str(Path(config.dataset).resolve()),
            "tuning_split_seeds": list(split_seeds),
            "tuning_seed": config.tuning_seed,
            "validation_rate": config.validation_rate,
            "feature_dropout_rate": config.feature_dropout_rate,
            "validation_mask_policy": VALIDATION_MASK_POLICY,
            "trials": config.trials,
            "params": {},
        }
    payload.setdefault("params", {})

    try:
        for rate, splits in splits_by_rate.items():
            for model in selected_models:
                rate_key = _rate_key(rate)
                existing = payload["params"].get(model.name, {}).get(rate_key)
                if (
                    isinstance(existing, dict)
                    and existing.get("checkpoint_selection")
                    == "best_validation_epoch"
                    and existing.get("validation_mask_policy")
                    == VALIDATION_MASK_POLICY
                    and existing.get("status") in {"success", "failed"}
                ):
                    print(
                        f"skip tuning {model.name} rate={rate:.0%} "
                        f"status={existing.get('status')}"
                    )
                    continue
                if tuning_devices is not None and tuning_executors is None:
                    # A shared worker pool may schedule one persistent process
                    # on different GPUs across trials. Each process then keeps
                    # a CUDA context and caching allocator on every GPU it
                    # touched. Pin one worker executor to each device instead.
                    tuning_executors = _create_device_executors(tuning_devices)
                space = dict(spaces.get(model.name, {}))
                space.update(model.params)
                objective_name = _tuning_objective(model.name, config.objective)

                def objective(params: dict[str, Any]) -> float:
                    if tuning_executors is None:
                        scores = [
                            _tuning_split_score(
                                model.name,
                                data.values,
                                split.train_observed,
                                split.validation,
                                params,
                                config.tuning_seed + split_index,
                                config.device,
                                config.threads,
                                data.seasonality,
                                data.feature_coordinates,
                                objective_name,
                            )
                            for split_index, split in enumerate(splits)
                        ]
                    else:
                        futures = [
                            tuning_executors[tuning_devices[split_index]].submit(
                                _tuning_split_score,
                                model.name,
                                data.values,
                                split.train_observed,
                                split.validation,
                                params,
                                config.tuning_seed + split_index,
                                tuning_devices[split_index],
                                config.threads,
                                data.seasonality,
                                data.feature_coordinates,
                                objective_name,
                            )
                            for split_index, split in enumerate(splits)
                        ]
                        scores = []
                        first_error = None
                        for future in futures:
                            try:
                                scores.append(future.result())
                            except Exception as error:
                                if first_error is None:
                                    first_error = error
                        if first_error is not None:
                            raise first_error
                    return float(sum(scores) / len(scores))

                try:
                    best_params, validation_score = optimize(
                        space,
                        config.trials,
                        config.tuning_seed + sum(split_seeds),
                        objective,
                    )
                    if validation_score is None:
                        validation_score = objective(best_params)
                    entry = {
                        "status": "success",
                        "checkpoint_selection": "best_validation_epoch",
                        "validation_mask_policy": VALIDATION_MASK_POLICY,
                        "params": best_params,
                        "objective": objective_name,
                        "validation_score": validation_score,
                        "n_validation": int(
                            sum(split.validation.sum() for split in splits)
                        ),
                        "n_tuning_splits": len(splits),
                        "completed_at": datetime.now(timezone.utc).isoformat(),
                    }
                    print(
                        f"tuned {model.name} rate={rate:.0%} "
                        f"{objective_name}={validation_score} over {len(splits)} splits"
                    )
                except Exception as error:
                    entry = {
                        "status": "failed",
                        "checkpoint_selection": "best_validation_epoch",
                        "validation_mask_policy": VALIDATION_MASK_POLICY,
                        "objective": objective_name,
                        "n_validation": int(
                            sum(split.validation.sum() for split in splits)
                        ),
                        "n_tuning_splits": len(splits),
                        "completed_at": datetime.now(timezone.utc).isoformat(),
                        "error": _error_payload(error),
                    }
                    print(
                        f"failed tuning {model.name} rate={rate:.0%}: "
                        f"{type(error).__name__}: {error}"
                    )
                payload["params"].setdefault(model.name, {})[rate_key] = entry
                _write_json(output_path, payload)
    finally:
        _shutdown_device_executors(tuning_executors)
    return payload


def run_experiment(
    config: ExperimentConfig,
    model_space_path: str | Path | None = None,
    model_names: Sequence[str] | None = None,
) -> tuple[int, int]:
    data = load_matrix(config.dataset)
    coverage_coordinates = _mask_coverage_coordinates(data)
    tuned = None
    if config.tuned_params is not None:
        tuned = _load_tuned_params(config.tuned_params)
    else:
        spaces = load_model_space(model_space_path)
    existing_results = load_results(config.output)
    if any(
        row.get("validation_mask_policy") != VALIDATION_MASK_POLICY
        for row in existing_results
    ):
        raise ValueError(
            "existing result JSON uses an incompatible validation mask policy; "
            "use a new output path"
        )
    selected_models = _selected_models(config, model_names)
    written = skipped = 0
    run_devices = config.run_devices
    if run_devices is not None and not run_devices:
        raise ValueError("'run_devices' must not be empty")
    executor_context = _device_executor_context(run_devices)
    pending: list[tuple[dict[str, Any], Any]] = []

    def finish(
        context: dict[str, Any],
        evaluation: dict[str, Any] | None = None,
        error: BaseException | None = None,
    ) -> None:
        nonlocal written, skipped
        identity = context["identity"]
        if error is None:
            assert evaluation is not None
            metrics = evaluation["metrics"]
            row = {
                "schema_version": 1,
                "run_id": context["run_id"],
                "status": "success",
                "created_at": datetime.now(timezone.utc).isoformat(),
                **identity,
                "n_test": context["n_test"],
                "realized_missing_rate": context["realized_missing_rate"],
                "n_validation": context["n_validation"],
                "metrics": metrics,
                "best_params": context["best_params"],
                "validation_score": context["validation_score"],
                "tuning_objective": context["tuning_objective"],
                "timing": {
                    "train_seconds": evaluation["train_seconds"],
                    "impute_seconds": evaluation["impute_seconds"],
                },
                "trained_epochs": evaluation["trained_epochs"],
                "best_epoch": evaluation["best_epoch"],
                "best_validation_score": evaluation["best_validation_score"],
            }
            score = metrics[config.objective]
            score_text = "undefined" if score is None else f"{score:.6g}"
            message = (
                f"[{written + 1}] {context['model_name']} "
                f"rate={context['rate']:.0%} seed={context['split_seed']} "
                f"{config.objective}={score_text}"
            )
        else:
            row = {
                "schema_version": 1,
                "run_id": context["run_id"],
                "status": "failed",
                "created_at": datetime.now(timezone.utc).isoformat(),
                **identity,
                "n_test": context["n_test"],
                "realized_missing_rate": context["realized_missing_rate"],
                "n_validation": context["n_validation"],
                "metrics": None,
                "validation_score": None,
                "tuning_objective": None,
                "timing": None,
                "trained_epochs": None,
                "best_epoch": None,
                "best_validation_score": None,
                "error": _error_payload(error),
            }
            message = (
                f"failed {context['model_name']} rate={context['rate']:.0%} "
                f"seed={context['split_seed']}: "
                f"{type(error).__name__}: {error}"
            )
        if append_result(config.output, row):
            written += 1
            print(message)
        else:
            skipped += 1

    with executor_context as executors:
        observed_count = int(np.isfinite(data.values).sum())
        for split_seed in config.seeds:
            masks = generate_nested_feature_dropout_masks(
                data.values,
                config.missing_rates,
                config.feature_dropout_rate,
                split_seed,
                coverage_coordinates=coverage_coordinates,
            )
            for rate, test_mask in masks.items():
                split = split_feature_dropout_validation(
                    data.values,
                    test_mask,
                    config.validation_rate,
                    split_seed,
                    config.feature_dropout_rate,
                )
                for model in selected_models:
                    base_identity = {
                        "dataset": str(Path(config.dataset).resolve()),
                        "model": model.name,
                        "missing_rate": rate,
                        "split_seed": split_seed,
                        "model_seed": split_seed,
                        "validation_rate": config.validation_rate,
                        "feature_dropout_rate": config.feature_dropout_rate,
                        "validation_mask_policy": VALIDATION_MASK_POLICY,
                        "objective": config.objective,
                        "device": config.device,
                        "checkpoint_selection": "best_validation_epoch",
                    }
                    best_params = None
                    try:
                        if tuned is None:
                            space = dict(spaces.get(model.name, {}))
                            space.update(model.params)
                            best_params, validation_score = optimize(
                                space,
                                0,
                                config.tuning_seed + split_seed,
                                lambda _: 0.0,
                            )
                            tuning_objective = None
                        else:
                            best_params = _params_for(tuned, model.name, rate)
                            tuned_rate = tuned["params"][model.name][_rate_key(rate)]
                            validation_score = tuned_rate.get("validation_score")
                            tuning_objective = tuned_rate.get("objective")
                        identity = {**base_identity, "best_params": best_params}
                        run_id = _run_id(identity)
                        if any(
                            row.get("run_id") == run_id
                            for row in load_results(config.output)
                        ):
                            skipped += 1
                            continue
                        context = {
                            "identity": identity,
                            "run_id": run_id,
                            "model_name": model.name,
                            "rate": rate,
                            "split_seed": split_seed,
                            "n_test": int(split.test.sum()),
                            "realized_missing_rate": float(
                                split.test.sum() / observed_count
                            ),
                            "n_validation": int(split.validation.sum()),
                            "best_params": best_params,
                            "validation_score": validation_score,
                            "tuning_objective": tuning_objective,
                        }
                        job_args = (
                            model.name,
                            data.values,
                            split.train_observed,
                            split.test,
                            best_params,
                            split_seed,
                            config.device,
                            config.threads,
                            data.seasonality,
                            data.feature_coordinates,
                            split.validation,
                            _tuning_objective(model.name, config.objective),
                        )
                        if executors is None:
                            evaluation = _evaluation_result(*job_args)
                            finish(context, evaluation=evaluation)
                        else:
                            device = run_devices[len(pending) % len(run_devices)]
                            job_args = (*job_args[:6], device, *job_args[7:])
                            future = executors[device].submit(
                                _evaluation_result, *job_args
                            )
                            pending.append((context, future))
                    except Exception as error:
                        identity = {**base_identity, "best_params": best_params}
                        context = {
                            "identity": identity,
                            "run_id": _run_id(identity),
                            "model_name": model.name,
                            "rate": rate,
                            "split_seed": split_seed,
                            "n_test": int(split.test.sum()),
                            "realized_missing_rate": float(
                                split.test.sum() / observed_count
                            ),
                            "n_validation": int(split.validation.sum()),
                            "best_params": best_params,
                            "validation_score": None,
                            "tuning_objective": None,
                        }
                        if any(
                            row.get("run_id") == context["run_id"]
                            for row in load_results(config.output)
                        ):
                            skipped += 1
                            continue
                        finish(context, error=error)

        for context, future in pending:
            try:
                finish(context, evaluation=future.result())
            except Exception as error:
                finish(context, error=error)
    return written, skipped


def tune_and_run_experiments(
    configs: Sequence[ExperimentConfig],
    model_space_path: str | Path | None = None,
) -> tuple[int, int]:
    """Tune and immediately evaluate each model across all datasets."""
    configs = tuple(configs)
    if not configs:
        return 0, 0

    model_names = tuple(model.name for model in configs[0].models)
    total_written = total_skipped = 0
    for model_name in model_names:
        for config in configs:
            if model_name not in {model.name for model in config.models}:
                continue
            if config.tuned_params is None:
                raise ValueError(
                    "run-after-tune requires 'tuned_params' in every "
                    "experiment configuration"
                )
            print(f"starting {model_name} on {config.name}")
            tune_experiment(
                config,
                config.tuned_params,
                model_space_path,
                model_names=(model_name,),
            )
            written, skipped = run_experiment(
                config,
                model_space_path,
                model_names=(model_name,),
            )
            total_written += written
            total_skipped += skipped
    return total_written, total_skipped
