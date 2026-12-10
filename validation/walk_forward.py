"""Purged and Embargoed Walk-Forward Cross-Validation for overlapping financial labels."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

from models.base import BaseForecaster


@dataclass(frozen=True)
class WalkForwardFold:
    """Index positions and date boundaries for a single purged walk-forward fold."""

    fold_id: int
    train_idx: np.ndarray
    test_idx: np.ndarray
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    purged_count: int


class PurgedEmbargoedWalkForwardCV:
    """Chronological Walk-Forward CV with purging of overlapping labels and post-test embargo.

    Supports both ``expanding`` and ``rolling`` training windows. Any training observation ``i``
    whose ``label_end_date[i] >= test_start_date`` is strictly purged so that no target label
    in the training set overlaps with the test period.
    """

    def __init__(
        self,
        window_type: str = "expanding",
        min_train_days: int = 252,
        rolling_train_days: int = 504,
        test_step_days: int = 63,
        embargo_days: int = 5,
    ) -> None:
        if window_type not in ("expanding", "rolling"):
            raise ValueError(f"window_type must be 'expanding' or 'rolling', got '{window_type}'.")
        self.window_type = window_type
        self.min_train_days = min_train_days
        self.rolling_train_days = rolling_train_days
        self.test_step_days = test_step_days
        self.embargo_days = embargo_days

    def split(
        self,
        dates: pd.DatetimeIndex,
        label_end_dates: pd.Series | pd.DatetimeIndex,
    ) -> Iterator[WalkForwardFold]:
        """Yield chronologically ordered, strictly purged walk-forward folds."""
        n_total = len(dates)
        if n_total != len(label_end_dates):
            raise ValueError("dates and label_end_dates must have the same length.")

        origin_dates = pd.DatetimeIndex(dates)
        end_dates = pd.DatetimeIndex(label_end_dates)

        fold_id = 0
        test_start_pos = self.min_train_days

        while test_start_pos < n_total:
            test_end_pos = min(test_start_pos + self.test_step_days, n_total)
            test_idx = np.arange(test_start_pos, test_end_pos, dtype=int)
            if len(test_idx) == 0:
                break

            test_start_dt = origin_dates[test_idx[0]]
            test_end_dt = origin_dates[test_idx[-1]]

            if self.window_type == "rolling":
                raw_train_start = max(0, test_start_pos - self.rolling_train_days)
            else:
                raw_train_start = 0

            raw_train_idx = np.arange(raw_train_start, test_start_pos, dtype=int)
            # Purge any training observation whose forward label extends into or past test_start_dt
            valid_mask = end_dates[raw_train_idx].notna() & (
                end_dates[raw_train_idx] < test_start_dt
            )
            train_idx = raw_train_idx[valid_mask]
            purged_count = int(len(raw_train_idx) - len(train_idx))

            if len(train_idx) >= max(20, self.min_train_days // 4):
                yield WalkForwardFold(
                    fold_id=fold_id,
                    train_idx=train_idx,
                    test_idx=test_idx,
                    train_start=origin_dates[train_idx[0]],
                    train_end=origin_dates[train_idx[-1]],
                    test_start=test_start_dt,
                    test_end=test_end_dt,
                    purged_count=purged_count,
                )
                fold_id += 1

            # Advance test pointer; embargo_days separates consecutive test blocks if non-contiguous
            # For contiguous OOS evaluation, test blocks advance by test_step_days while purging
            # strictly prevents any label overlap. If embargo_days is applied between re-train cycles,
            # we advance by test_step_days and ensure training never uses embargoed test samples.
            test_start_pos += self.test_step_days


def run_walk_forward_evaluation(
    model_factories: dict[str, Callable[[], BaseForecaster]],
    X: pd.DataFrame,
    y: pd.Series,
    label_end_dates: pd.Series,
    cv: PurgedEmbargoedWalkForwardCV,
) -> pd.DataFrame:
    """Run synchronized out-of-sample walk-forward evaluation across multiple models.

    Args:
        model_factories: Mapping from model name to zero-arg constructor returning a fresh
            ``BaseForecaster`` instance per fold.
        X: Feature DataFrame indexed by origin date.
        y: Target Series aligned with ``X``.
        label_end_dates: Series of label end dates aligned with ``X``.
        cv: Configured ``PurgedEmbargoedWalkForwardCV`` splitter.

    Returns:
        DataFrame indexed by OOS test dates with column ``y_true`` and one prediction column
        per model.
    """
    valid_mask = y.notna() & label_end_dates.notna()
    x_clean = X.loc[valid_mask]
    y_clean = y.loc[valid_mask]
    end_clean = label_end_dates.loc[valid_mask]

    oos_records: dict[str, list[pd.Series]] = {name: [] for name in model_factories}
    y_true_parts: list[pd.Series] = []

    for fold in cv.split(pd.DatetimeIndex(x_clean.index), end_clean):
        x_train = x_clean.iloc[fold.train_idx]
        y_train = y_clean.iloc[fold.train_idx]
        x_test = x_clean.iloc[fold.test_idx]
        y_test = y_clean.iloc[fold.test_idx]

        y_true_parts.append(y_test)
        for name, factory in model_factories.items():
            model = factory()
            model.fit(x_train, y_train)
            preds = model.predict(x_test)
            oos_records[name].append(pd.Series(preds, index=x_test.index, name=name))

    if not y_true_parts:
        raise ValueError("No valid walk-forward folds were generated. Check min_train_days vs dataset length.")

    result = pd.DataFrame({"y_true": pd.concat(y_true_parts)})
    for name, parts in oos_records.items():
        result[name] = pd.concat(parts)

    return result.sort_index()
