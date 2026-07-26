"""Optuna search-space handling."""

from __future__ import annotations

from itertools import product
import math
from typing import Any, Callable

import optuna


_MAX_FAILED_RESAMPLES = 20


def fixed_params(space: dict[str, Any]) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for name, definition in space.items():
        if not isinstance(definition, dict):
            params[name] = definition
        elif "choices" in definition:
            params[name] = definition["choices"][0]
        elif definition.get("type") in {"int", "float"}:
            params[name] = definition["low"]
        else:
            raise ValueError(f"invalid search-space entry: {name}")
    return params


def sample(trial: optuna.Trial, space: dict[str, Any]) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for name, definition in space.items():
        if not isinstance(definition, dict):
            params[name] = definition
        elif "choices" in definition:
            choices = definition["choices"]
            if any(isinstance(value, list) for value in choices):
                index = trial.suggest_int(name, 0, len(choices) - 1)
                params[name] = choices[index]
            else:
                params[name] = trial.suggest_categorical(name, choices)
        elif definition.get("type") == "int":
            params[name] = trial.suggest_int(
                name,
                int(definition["low"]),
                int(definition["high"]),
                step=int(definition.get("step", 1)),
                log=bool(definition.get("log", False)),
            )
        elif definition.get("type") == "float":
            params[name] = trial.suggest_float(
                name,
                float(definition["low"]),
                float(definition["high"]),
                log=bool(definition.get("log", False)),
            )
        else:
            raise ValueError(f"invalid search-space entry: {name}")
    return params


def _finite_candidates(
    space: dict[str, Any], max_candidates: int
) -> list[dict[str, Any]] | None:
    """Enumerate a small finite space, or return None for continuous spaces."""
    names: list[str] = []
    values: list[list[Any]] = []
    total = 1

    for name, definition in space.items():
        names.append(name)
        if not isinstance(definition, dict):
            candidates = [definition]
        elif "choices" in definition:
            candidates = list(definition["choices"])
        elif definition.get("type") == "int":
            low = int(definition["low"])
            high = int(definition["high"])
            step = int(definition.get("step", 1))
            candidates = list(range(low, high + 1, step))
        elif definition.get("type") == "float":
            # A float interval has infinitely many possible values, so it
            # cannot be exhaustively enumerated.
            return None
        else:
            raise ValueError(f"invalid search-space entry: {name}")

        values.append(candidates)
        total *= len(candidates)
        if total > max_candidates:
            return None

    return [
        dict(zip(names, combination))
        for combination in product(*values)
    ]


def _parameter_key(value: Any) -> Any:
    """Return a hashable, type-preserving key for sampled parameters."""
    if isinstance(value, dict):
        return (
            "dict",
            tuple(
                (key, _parameter_key(item))
                for key, item in sorted(value.items())
            ),
        )
    if isinstance(value, list):
        return ("list", tuple(_parameter_key(item) for item in value))
    if isinstance(value, tuple):
        return ("tuple", tuple(_parameter_key(item) for item in value))
    try:
        hash(value)
    except TypeError:
        return (type(value).__qualname__, repr(value))
    return (type(value).__qualname__, value)


def _finite_axes(
    space: dict[str, Any],
) -> list[tuple[str, Any]] | None:
    """Return indexable axes for a fully discrete search space."""
    axes: list[tuple[str, Any]] = []
    for name, definition in space.items():
        if not isinstance(definition, dict):
            values = (definition,)
        elif "choices" in definition:
            values = tuple(definition["choices"])
        elif definition.get("type") == "int":
            values = range(
                int(definition["low"]),
                int(definition["high"]) + 1,
                int(definition.get("step", 1)),
            )
        elif definition.get("type") == "float":
            return None
        else:
            raise ValueError(f"invalid search-space entry: {name}")
        axes.append((name, values))
    return axes


def _finite_candidate_at(
    axes: list[tuple[str, Any]], index: int
) -> dict[str, Any]:
    """Decode one mixed-radix index without materializing the product."""
    params: dict[str, Any] = {}
    for name, values in reversed(axes):
        index, offset = divmod(index, len(values))
        params[name] = values[offset]
    return {name: params[name] for name, _ in axes}


def _van_der_corput(index: int) -> float:
    """Return a deterministic, non-repeating point strictly inside (0, 1)."""
    value = 0.0
    denominator = 1.0
    while index:
        index, remainder = divmod(index, 2)
        denominator *= 2.0
        value += remainder / denominator
    return value


def _fallback_candidate(
    space: dict[str, Any],
    base: dict[str, Any],
    excluded: set[Any],
    finite_cursor: int,
) -> tuple[dict[str, Any] | None, int]:
    """Choose a guaranteed non-excluded candidate, if one exists."""
    axes = _finite_axes(space)
    if axes is not None:
        total = math.prod(len(values) for _, values in axes)
        while finite_cursor < total:
            candidate = _finite_candidate_at(axes, finite_cursor)
            finite_cursor += 1
            if _parameter_key(candidate) not in excluded:
                return candidate, finite_cursor
        return None, finite_cursor

    # A continuous space cannot be enumerated. Keep all other values fixed and
    # generate more distinct values than the finite excluded set; therefore at
    # least one candidate is new whenever a non-degenerate float axis exists.
    for name, definition in space.items():
        if not isinstance(definition, dict):
            continue
        if definition.get("type") == "float":
            low = float(definition["low"])
            high = float(definition["high"])
            if not low < high:
                continue
            for index in range(1, len(excluded) + 2):
                fraction = _van_der_corput(index)
                if definition.get("log", False):
                    value = math.exp(
                        math.log(low)
                        + fraction * (math.log(high) - math.log(low))
                    )
                else:
                    value = low + fraction * (high - low)
                candidate = dict(base)
                candidate[name] = value
                if _parameter_key(candidate) not in excluded:
                    return candidate, finite_cursor

            # Floating-point rounding can collapse low-discrepancy points in a
            # very narrow interval. Scan representable values as a strict
            # fallback: a finite excluded set cannot cover the first N + 1
            # distinct values unless the interval is exhausted.
            value = low
            for _ in range(len(excluded) + 1):
                candidate = dict(base)
                candidate[name] = value
                if _parameter_key(candidate) not in excluded:
                    return candidate, finite_cursor
                next_value = math.nextafter(value, high)
                if next_value == value or next_value > high:
                    break
                value = next_value

    # Mixed spaces can still have discrete alternatives even if every float
    # interval is degenerate.
    for name, definition in space.items():
        alternatives: Any
        if not isinstance(definition, dict):
            continue
        if "choices" in definition:
            alternatives = definition["choices"]
        elif definition.get("type") == "int":
            alternatives = range(
                int(definition["low"]),
                int(definition["high"]) + 1,
                int(definition.get("step", 1)),
            )
        else:
            continue
        for value in alternatives:
            candidate = dict(base)
            candidate[name] = value
            if _parameter_key(candidate) not in excluded:
                return candidate, finite_cursor
    return None, finite_cursor


def _enqueued_params(
    params: dict[str, Any], space: dict[str, Any]
) -> dict[str, Any]:
    """Convert model parameters to the values represented in an Optuna trial."""
    enqueued: dict[str, Any] = {}
    for name, definition in space.items():
        if not isinstance(definition, dict):
            continue
        value = params[name]
        if "choices" in definition and any(
            isinstance(choice, list) for choice in definition["choices"]
        ):
            enqueued[name] = definition["choices"].index(value)
        else:
            enqueued[name] = value
    return enqueued


def optimize(
    space: dict[str, Any],
    trials: int,
    seed: int,
    objective: Callable[[dict[str, Any]], float],
) -> tuple[dict[str, Any], float | None]:
    searchable = any(
        isinstance(value, dict)
        and (
            "choices" in value
            or value.get("type") in {"int", "float"}
        )
        and not (
            "choices" in value and len(value["choices"]) == 1
        )
        for value in space.values()
    )
    if trials <= 0 or not searchable:
        return fixed_params(space), None

    exhaustive = _finite_candidates(space, trials)
    if exhaustive is not None and len(exhaustive) <= trials:
        best_params: dict[str, Any] | None = None
        best_value: float | None = None
        last_error: tuple[str, str] | None = None
        for params in exhaustive:
            try:
                value = float(objective(params))
            except Exception as error:
                # Keep trying other combinations when one configuration is
                # numerically unstable or otherwise invalid.
                last_error = (type(error).__name__, str(error))
                continue
            if best_value is None or value < best_value:
                best_params = params
                best_value = value
        if best_params is None or best_value is None:
            detail = ""
            if last_error is not None:
                detail = f": {last_error[0]}: {last_error[1]}"
            raise RuntimeError(
                f"all {len(exhaustive)} hyperparameter candidates failed"
                f"{detail}"
            )
        return best_params, best_value

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    last_error: tuple[str, str] | None = None
    cached_errors: dict[Any, tuple[str, str]] = {}
    attempted_keys: set[Any] = set()
    fallback_keys: set[Any] = set()
    attempted = 0
    rejected = False
    rejected_params: dict[str, Any] | None = None
    consecutive_rejections = 0
    finite_cursor = 0
    search_exhausted = False

    def evaluate(trial: optuna.Trial) -> float:
        nonlocal attempted, last_error, rejected, rejected_params
        params = sample(trial, space)
        key = _parameter_key(params)
        if key in cached_errors:
            # Record a cheap pruned trial without training an already-failed
            # parameter combination again.
            error_type, message = cached_errors[key]
            rejected = True
            rejected_params = params
            raise optuna.TrialPruned(
                f"parameter combination previously failed with "
                f"{error_type}: {message}"
            )
        attempted += 1
        attempted_keys.add(key)
        try:
            return objective(params)
        except Exception as error:
            # Some model configurations can become numerically unstable (for
            # example, high-rank CountLV trials). Treat those configurations
            # as failed trials and let Optuna continue searching.
            error_detail = (type(error).__name__, str(error))
            last_error = error_detail
            # Do not cache the exception itself: its traceback may retain a
            # failed model and its device allocations.
            cached_errors[key] = error_detail
            raise

    while attempted < trials:
        rejected = False
        rejected_params = None
        study.optimize(evaluate, n_trials=1, catch=(Exception,))
        if not rejected:
            consecutive_rejections = 0
            continue

        consecutive_rejections += 1
        if consecutive_rejections < _MAX_FAILED_RESAMPLES:
            continue

        assert rejected_params is not None
        excluded = attempted_keys | fallback_keys
        fallback, finite_cursor = _fallback_candidate(
            space,
            rejected_params,
            excluded,
            finite_cursor,
        )
        if fallback is None:
            search_exhausted = True
            break
        fallback_keys.add(_parameter_key(fallback))
        study.enqueue_trial(_enqueued_params(fallback, space))
        consecutive_rejections = 0

    completed = [
        trial
        for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE
        and trial.value is not None
    ]
    if not completed:
        detail = ""
        if last_error is not None:
            detail = f": {last_error[0]}: {last_error[1]}"
        exhausted = " (search space exhausted)" if search_exhausted else ""
        raise RuntimeError(
            f"all {attempted} hyperparameter trials failed{exhausted}{detail}"
        )
    best_trial = min(completed, key=lambda trial: float(trial.value))
    return sample(optuna.trial.FixedTrial(best_trial.params), space), (
        float(best_trial.value)
    )
