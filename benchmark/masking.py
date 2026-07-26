"""Reproducible masks for train, validation, and test."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# This value versions the complete train/validation/test split policy.  It is
# persisted in tuning and result artifacts so masks produced by an older
# policy cannot be reused accidentally.
VALIDATION_MASK_POLICY = "test_feature_disjoint_mode_coverage_v2"


@dataclass(frozen=True)
class MaskSplit:
    train_observed: np.ndarray
    validation: np.ndarray
    test: np.ndarray

    @property
    def model_missing(self) -> np.ndarray:
        return ~self.train_observed


def _round_count(value: float) -> int:
    # np.rint provides a documented, platform-independent round-to-even rule.
    return int(np.rint(value))


def _generate_nested_block_masks(
    observed: np.ndarray,
    rates: tuple[float, ...] | list[float],
    seed: int,
) -> dict[float, np.ndarray]:
    ordered_rates = tuple(float(rate) for rate in rates)
    if not ordered_rates or tuple(sorted(set(ordered_rates))) != ordered_rates:
        raise ValueError("rates must be unique and increasing")
    if ordered_rates[0] <= 0 or ordered_rates[-1] >= 1:
        raise ValueError("rates must be in (0, 1)")

    time_count, feature_count = observed.shape
    masks = {rate: np.zeros_like(observed) for rate in ordered_rates}
    max_block = _round_count(0.05 * time_count)
    if max_block == 0 and any(
        _round_count(observed[:, feature].sum() * ordered_rates[-1]) > 0
        for feature in range(feature_count)
    ):
        raise ValueError("T is too short: round(0.05T) is zero")

    for feature in range(feature_count):
        rng = np.random.default_rng(np.random.SeedSequence([seed, feature]))
        selected = np.zeros(time_count, dtype=bool)
        attempts_without_progress = 0
        for rate in ordered_rates:
            target = _round_count(int(observed[:, feature].sum()) * rate)
            while int(selected.sum()) < target:
                length = _round_count(float(rng.uniform(0.0, 0.05 * time_count)))
                if length == 0:
                    attempts_without_progress += 1
                    if attempts_without_progress > 100_000:
                        raise RuntimeError("unable to generate missing block")
                    continue
                start = int(rng.integers(0, time_count - length + 1))
                candidates = np.flatnonzero(
                    observed[start : start + length, feature]
                    & ~selected[start : start + length]
                ) + start
                remaining = target - int(selected.sum())
                selected[candidates[:remaining]] = True
                if candidates.size:
                    attempts_without_progress = 0
                else:
                    attempts_without_progress += 1
                if attempts_without_progress > max(100_000, time_count * 1_000):
                    raise RuntimeError(
                        f"unable to reach rate {rate:g} for feature {feature}"
                    )
            masks[rate][:, feature] = selected
    return masks


def generate_nested_test_masks(
    values: np.ndarray,
    rates: tuple[float, ...] | list[float],
    seed: int,
) -> dict[float, np.ndarray]:
    """Generate exact, feature-wise nested block masks.

    Block lengths are round(U(0, 0.05T)); overlap is allowed. When a block
    would cross a target, only its earliest newly selected observed positions
    are retained.
    """
    if values.ndim != 2:
        raise ValueError("values must have shape (time, feature)")
    return _generate_nested_block_masks(np.isfinite(values), rates, seed)


def generate_nested_feature_dropout_masks(
    values: np.ndarray,
    rates: tuple[float, ...] | list[float],
    feature_missing_rate: float = 0.98,
    seed: int = 0,
    coverage_coordinates: np.ndarray | None = None,
) -> dict[float, np.ndarray]:
    """Generate nested masks by dropping whole features almost completely.

    For each feature, a random sample of ``feature_missing_rate`` of its
    originally observed positions is prepared; increasing rates then add these
    prepared feature masks in one fixed order.  When ``coverage_coordinates``
    is supplied, a seeded greedy set cover is placed at the start of that
    order.  Consequently every requested mask contains at least one feature
    for every level of every supplied mode.  Remaining features retain their
    seeded random order.

    At least one originally observed position is always left unmasked in each
    feature.  If this makes a requested mode level impossible to cover, the
    function raises a descriptive error.
    """
    if values.ndim != 2:
        raise ValueError("values must have shape (time, feature)")
    ordered_rates = tuple(float(rate) for rate in rates)
    if not ordered_rates or tuple(sorted(set(ordered_rates))) != ordered_rates:
        raise ValueError("rates must be unique and increasing")
    if ordered_rates[0] <= 0 or ordered_rates[-1] >= 1:
        raise ValueError("rates must be in (0, 1)")
    if not 0 < feature_missing_rate < 1:
        raise ValueError("feature_missing_rate must be in (0, 1)")

    observed = np.isfinite(values)
    target_counts = [
        _round_count(int(observed.sum()) * rate) for rate in ordered_rates
    ]
    rng = np.random.default_rng(seed)
    feature_count = values.shape[1]
    if feature_count == 0:
        raise ValueError("values must contain at least one feature")

    prepared_counts = np.zeros(feature_count, dtype=np.int64)
    for feature in range(feature_count):
        observed_count = int(observed[:, feature].sum())
        prepared_counts[feature] = min(
            _round_count(observed_count * feature_missing_rate),
            max(0, observed_count - 1),
        )

    random_order = [int(value) for value in rng.permutation(feature_count)]
    minimum_prefix = 0
    if coverage_coordinates is not None:
        coordinates = np.asarray(coverage_coordinates)
        if coordinates.ndim != 2 or coordinates.shape[0] != feature_count:
            raise ValueError(
                "coverage_coordinates must have shape (feature_count, mode_count)"
            )
        if coordinates.shape[1] == 0:
            raise ValueError("coverage_coordinates must contain at least one mode")
        if not np.issubdtype(coordinates.dtype, np.integer) or np.any(
            coordinates < 0
        ):
            raise ValueError(
                "coverage_coordinates must contain non-negative integers"
            )

        uncovered = {
            (mode, int(level))
            for mode in range(coordinates.shape[1])
            for level in np.unique(coordinates[:, mode])
        }
        available = {
            feature for feature in random_order if prepared_counts[feature] > 0
        }
        mandatory: list[int] = []
        while uncovered:
            best_feature = None
            best_new_levels: set[tuple[int, int]] = set()
            # Iterating in random_order provides reproducible random tie breaks.
            for feature in random_order:
                if feature not in available:
                    continue
                new_levels = {
                    (mode, int(coordinates[feature, mode]))
                    for mode in range(coordinates.shape[1])
                } & uncovered
                if len(new_levels) > len(best_new_levels):
                    best_feature = feature
                    best_new_levels = new_levels
            if best_feature is None or not best_new_levels:
                missing = ", ".join(
                    f"mode {mode} level {level}" for mode, level in sorted(uncovered)
                )
                raise ValueError(
                    "cannot cover requested feature-coordinate levels while "
                    f"retaining one training observation per feature: {missing}"
                )
            mandatory.append(best_feature)
            available.remove(best_feature)
            uncovered -= best_new_levels

        mandatory_set = set(mandatory)
        random_order = mandatory + [
            feature for feature in random_order if feature not in mandatory_set
        ]
        minimum_prefix = len(mandatory)

    feature_masks: list[tuple[int, np.ndarray]] = []
    feature_counts: list[int] = []
    for feature in random_order:
        candidates = np.flatnonzero(observed[:, feature])
        count = int(prepared_counts[feature])
        mask = np.zeros(values.shape[0], dtype=bool)
        if count:
            mask[rng.choice(candidates, size=count, replace=False)] = True
        feature_masks.append((feature, mask))
        feature_counts.append(count)

    masks = {rate: np.zeros_like(observed, dtype=bool) for rate in ordered_rates}
    cumulative_counts = np.cumsum(feature_counts)
    for rate, target in zip(ordered_rates, target_counts):
        prefix_count = int(np.argmin(np.abs(cumulative_counts - target))) + 1
        prefix_count = max(prefix_count, minimum_prefix)
        for feature, feature_mask in feature_masks[:prefix_count]:
            masks[rate][:, feature] = feature_mask
    return masks


def split_feature_dropout_validation(
    values: np.ndarray,
    test_mask: np.ndarray,
    rate: float,
    seed: int,
    feature_missing_rate: float = 0.98,
) -> MaskSplit:
    """Create a feature-dropout validation mask disjoint from test features.

    Validation may only select features that contain no test positions.  This
    prevents the second feature-dropout pass from removing the few observations
    retained for a test feature.  At least one training observation is also
    retained for every originally observed feature.
    """
    observed = np.isfinite(values)
    if test_mask.shape != values.shape or np.any(test_mask & ~observed):
        raise ValueError("test mask must contain originally observed values only")
    if not 0 < rate < 1:
        raise ValueError("validation rate must be in (0, 1)")
    if not 0 < feature_missing_rate < 1:
        raise ValueError("feature_missing_rate must be in (0, 1)")

    remaining = observed & ~test_mask
    observed_features = observed.any(axis=0)
    empty_after_test = observed_features & ~remaining.any(axis=0)
    if empty_after_test.any():
        features = ", ".join(
            str(int(value)) for value in np.flatnonzero(empty_after_test)
        )
        raise ValueError(
            "test mask leaves no training observations for feature(s): " + features
        )

    target = _round_count(int(remaining.sum()) * rate)
    if target <= 0:
        raise ValueError("validation target must contain at least one observation")

    # A feature selected for test is never eligible for validation, even at
    # positions that remain observed after the test mask is applied.
    eligible = ~test_mask.any(axis=0)
    rng = np.random.default_rng(seed + 1_000_003)
    feature_masks: list[tuple[int, np.ndarray]] = []
    feature_counts: list[int] = []
    for feature in rng.permutation(values.shape[1]):
        feature = int(feature)
        if not eligible[feature]:
            continue
        candidates = np.flatnonzero(remaining[:, feature])
        # Capping at n - 1 makes the guarantee robust for short or sparse
        # features for which round(feature_missing_rate * n) would equal n.
        count = min(
            _round_count(len(candidates) * feature_missing_rate),
            max(0, len(candidates) - 1),
        )
        if count == 0:
            continue
        mask = np.zeros(values.shape[0], dtype=bool)
        mask[rng.choice(candidates, size=count, replace=False)] = True
        feature_masks.append((feature, mask))
        feature_counts.append(count)

    capacity = sum(feature_counts)
    if capacity < target:
        raise ValueError(
            "not enough test-disjoint observations to build validation mask: "
            f"target={target}, capacity={capacity}"
        )

    cumulative_counts = np.cumsum(feature_counts)
    prefix_count = int(np.argmin(np.abs(cumulative_counts - target))) + 1
    validation = np.zeros_like(observed, dtype=bool)
    for feature, feature_mask in feature_masks[:prefix_count]:
        validation[:, feature] = feature_mask

    train_observed = remaining & ~validation
    empty_after_validation = observed_features & ~train_observed.any(axis=0)
    if empty_after_validation.any():
        raise AssertionError("validation mask removed the final training observation")
    if np.any(validation & test_mask):
        raise AssertionError("validation and test masks overlap")
    return MaskSplit(train_observed, validation, test_mask.copy())


def split_validation(
    values: np.ndarray,
    test_mask: np.ndarray,
    rate: float,
    seed: int,
) -> MaskSplit:
    observed = np.isfinite(values)
    if test_mask.shape != values.shape or np.any(test_mask & ~observed):
        raise ValueError("test mask must contain originally observed values only")
    remaining = observed & ~test_mask
    validation = _generate_nested_block_masks(
        remaining,
        (rate,),
        seed + 1_000_003,
    )[rate]
    train_observed = observed & ~test_mask & ~validation
    if np.any(validation & test_mask):
        raise AssertionError("validation and test masks overlap")
    return MaskSplit(train_observed, validation, test_mask.copy())
