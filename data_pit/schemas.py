"""Data integrity schemas and YAML configuration loaders for the PIT data layer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pandera as pa
import yaml
from pandera import Check, Column, DataFrameSchema

MACRO_VINTAGE_SCHEMA = DataFrameSchema(
    columns={
        "series_id": Column(str, nullable=False),
        "observation_date": Column("datetime64[ns]", nullable=False),
        "realtime_start": Column("datetime64[ns]", nullable=False),
        "realtime_end": Column("datetime64[ns]", nullable=False),
        "value": Column(float, nullable=False, coerce=True),
    },
    checks=[
        Check(
            lambda df: (df["realtime_start"] >= df["observation_date"]).all(),
            error="realtime_start must be on or after observation_date (publication lag violation).",
        ),
        Check(
            lambda df: (df["realtime_end"] >= df["realtime_start"]).all(),
            error="realtime_end must be on or after realtime_start.",
        ),
    ],
    strict=False,
    coerce=True,
)


RATES_SCHEMA = DataFrameSchema(
    columns={
        "date": Column("datetime64[ns]", nullable=False),
        "series_id": Column(str, nullable=False),
        "value": Column(float, nullable=False, coerce=True),
    },
    strict=False,
    coerce=True,
)


MARKET_ETF_SCHEMA = DataFrameSchema(
    columns={
        "date": Column("datetime64[ns]", nullable=False),
        "ticker": Column(str, nullable=False),
        "open": Column(float, Check.gt(0.0), nullable=False, coerce=True),
        "high": Column(float, Check.gt(0.0), nullable=False, coerce=True),
        "low": Column(float, Check.gt(0.0), nullable=False, coerce=True),
        "close": Column(float, Check.gt(0.0), nullable=False, coerce=True),
        "adj_close": Column(float, Check.gt(0.0), nullable=False, coerce=True),
        "volume": Column(float, Check.ge(0.0), nullable=False, coerce=True),
    },
    strict=False,
    coerce=True,
)


VOL_INDEX_SCHEMA = DataFrameSchema(
    columns={
        "date": Column("datetime64[ns]", nullable=False),
        "ticker": Column(str, nullable=False),
        "value": Column(float, Check.ge(0.0), nullable=False, coerce=True),
    },
    strict=False,
    coerce=True,
)


def _normalize_date_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Convert date columns to timezone-naive datetime64[ns]."""
    out = df.copy()
    for col in columns:
        if col in out.columns:
            out[col] = pd.to_datetime(out[col], utc=False).dt.tz_localize(None)
    return out


def validate_macro_vintages(df: pd.DataFrame) -> pd.DataFrame:
    """Validate bitemporal macroeconomic vintage observations."""
    normalized = _normalize_date_columns(
        df, ["observation_date", "realtime_start", "realtime_end"]
    )
    validated = MACRO_VINTAGE_SCHEMA.validate(normalized)
    dupes = validated.duplicated(
        subset=["series_id", "observation_date", "realtime_start"]
    )
    if dupes.any():
        raise pa.errors.SchemaError(
            schema=MACRO_VINTAGE_SCHEMA,
            data=validated,
            message="Duplicate (series_id, observation_date, realtime_start) keys detected.",
        )
    return validated


def validate_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Validate daily Treasury yield observations."""
    normalized = _normalize_date_columns(df, ["date"])
    return RATES_SCHEMA.validate(normalized)


def validate_market_etfs(df: pd.DataFrame) -> pd.DataFrame:
    """Validate daily ETF OHLCV observations."""
    normalized = _normalize_date_columns(df, ["date"])
    return MARKET_ETF_SCHEMA.validate(normalized)


def validate_vol_indices(df: pd.DataFrame) -> pd.DataFrame:
    """Validate daily implied volatility and tail-risk index observations."""
    normalized = _normalize_date_columns(df, ["date"])
    return VOL_INDEX_SCHEMA.validate(normalized)


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file into a dictionary."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {config_path}, got {type(data).__name__}")
    return data
