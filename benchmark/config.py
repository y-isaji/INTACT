"""Configuration loading and validation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RATES = tuple(i / 10 for i in range(1, 9))
DEFAULT_SEEDS = (0, 1, 2, 3, 4)


@dataclass(frozen=True)
class ModelConfig:
    name: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExperimentConfig:
    dataset: str
    models: tuple[ModelConfig, ...]
    output: Path
    missing_rates: tuple[float, ...] = DEFAULT_RATES
    feature_dropout_rate: float = 0.98
    seeds: tuple[int, ...] = DEFAULT_SEEDS
    trials: int = 20
    tuning_seed: int = 10_000
    tuning_split_seed: int | None = None
    tuning_split_seeds: tuple[int, ...] | None = None
    tuned_params: Path | None = None
    run_after_tune: bool = False
    validation_rate: float = 0.1
    objective: str = "MAE"
    device: str = "cpu"
    tuning_devices: tuple[str, ...] | None = None
    run_devices: tuple[str, ...] | None = None
    threads: int = 1
    name: str = "experiment"


def _rate(value: Any) -> float:
    rate = float(value)
    if rate > 1:
        rate /= 100
    if not 0 < rate < 1:
        raise ValueError(f"missing rate must be in (0, 1): {value}")
    return rate


def _slug_from_path(path: str | Path) -> str:
    target = Path(str(path))
    name = target.name
    for suffix in (".csv.gz", ".csv", ".gz"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    parent = target.parent.name
    return f"{parent}-{name}" if parent and parent != "." else name


def _resolve_path(value: str | Path) -> Path:
    target = Path(str(value))
    if not target.is_absolute():
        target = (ROOT / target).resolve()
    return target


def _format_path_template(value: Any, name: str) -> Path | None:
    if value is None:
        return None
    return _resolve_path(str(value).format(name=name))


def _parse_models(raw: dict[str, Any]) -> tuple[ModelConfig, ...]:
    if "models" not in raw:
        raise ValueError("experiment JSON requires 'models'")
    models: list[ModelConfig] = []
    for item in raw["models"]:
        if isinstance(item, str):
            models.append(ModelConfig(item))
        elif isinstance(item, dict) and item.get("name"):
            models.append(
                ModelConfig(
                    name=str(item["name"]),
                    params=dict(item.get("params", {})),
                )
            )
        else:
            raise ValueError("each model must be a name or an object with 'name'")
    if not models:
        raise ValueError("'models' must not be empty")
    return tuple(models)


def _build_experiment(raw: dict[str, Any], dataset_item: Any) -> ExperimentConfig:
    if isinstance(dataset_item, str):
        dataset_value = dataset_item
        name = _slug_from_path(dataset_item)
    elif isinstance(dataset_item, dict) and dataset_item.get("path"):
        dataset_value = str(dataset_item["path"])
        name = str(dataset_item.get("name") or _slug_from_path(dataset_value))
    else:
        raise ValueError("dataset entries must be paths or objects with 'path'")

    models = _parse_models(raw)
    rates = tuple(_rate(value) for value in raw.get("missing_rates", DEFAULT_RATES))
    if tuple(sorted(set(rates))) != rates:
        raise ValueError("'missing_rates' must be unique and increasing")
    seeds = tuple(int(value) for value in raw.get("seeds", DEFAULT_SEEDS))
    if not seeds:
        raise ValueError("'seeds' must not be empty")

    dataset = _resolve_path(dataset_value)
    output = _format_path_template(
        raw.get("output", "outputs/{name}-results.json"),
        name,
    )
    if output is None:
        raise ValueError("'output' must not be null")
    tuned_params_path = _format_path_template(raw.get("tuned_params"), name)

    validation_rate = float(raw.get("validation_rate", 0.1))
    if not 0 < validation_rate < 1:
        raise ValueError("'validation_rate' must be in (0, 1)")
    feature_dropout_rate = _rate(raw.get("feature_dropout_rate", 0.98))
    objective = str(raw.get("objective", "MAE"))
    if objective not in {"RMSE", "MAE", "idiv"}:
        raise ValueError("'objective' must be RMSE, MAE, or idiv")
    tuning_devices = raw.get("tuning_devices")
    if tuning_devices is not None:
        if (
            not isinstance(tuning_devices, list)
            or not tuning_devices
            or any(not isinstance(value, str) or not value for value in tuning_devices)
        ):
            raise ValueError(
                "'tuning_devices' must be a non-empty array of device strings"
            )
        tuning_devices = tuple(tuning_devices)
    run_devices = raw.get("run_devices")
    if run_devices is not None:
        if (
            not isinstance(run_devices, list)
            or not run_devices
            or any(not isinstance(value, str) or not value for value in run_devices)
        ):
            raise ValueError(
                "'run_devices' must be a non-empty array of device strings"
            )
        run_devices = tuple(run_devices)
    tuning_split_seeds = raw.get("tuning_split_seeds")
    if tuning_split_seeds is not None:
        tuning_split_seeds = tuple(int(value) for value in tuning_split_seeds)
        if not tuning_split_seeds:
            raise ValueError("'tuning_split_seeds' must not be empty")
    elif raw.get("tuning_split_seed") is not None:
        tuning_split_seeds = (int(raw["tuning_split_seed"]),)
    else:
        tuning_split_seeds = None
    run_after_tune = raw.get("run_after_tune", False)
    if not isinstance(run_after_tune, bool):
        raise ValueError("'run_after_tune' must be a boolean")

    return ExperimentConfig(
        dataset=str(dataset),
        models=models,
        output=output,
        missing_rates=rates,
        feature_dropout_rate=feature_dropout_rate,
        seeds=seeds,
        trials=max(0, int(raw.get("trials", 20))),
        tuning_seed=int(raw.get("tuning_seed", 10_000)),
        tuning_split_seed=(
            None
            if raw.get("tuning_split_seed") is None
            else int(raw["tuning_split_seed"])
        ),
        tuning_split_seeds=tuning_split_seeds,
        tuned_params=tuned_params_path,
        run_after_tune=run_after_tune,
        validation_rate=validation_rate,
        objective=objective,
        device=str(raw.get("device", "cpu")),
        tuning_devices=tuning_devices,
        run_devices=run_devices,
        threads=max(1, int(raw.get("threads", 1))),
        name=name,
    )


def load_experiments(path: str | Path) -> tuple[ExperimentConfig, ...]:
    config_path = Path(path).resolve()
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("experiment JSON must contain an object")
    if "datasets" in raw:
        datasets = raw["datasets"]
        if not isinstance(datasets, list) or not datasets:
            raise ValueError("'datasets' must be a non-empty array")
        return tuple(_build_experiment(raw, item) for item in datasets)
    if "dataset" not in raw:
        raise ValueError("experiment JSON requires 'dataset' or 'datasets'")
    return (_build_experiment(raw, raw["dataset"]),)


def load_experiment(path: str | Path) -> ExperimentConfig:
    configs = load_experiments(path)
    if len(configs) != 1:
        raise ValueError(
            "this JSON contains multiple datasets; use load_experiments instead"
        )
    return configs[0]


def load_model_space(path: str | Path | None = None) -> dict[str, Any]:
    target = Path(path) if path else ROOT / "config" / "model-space.json"
    value = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("model-space JSON must contain an object")
    return value
