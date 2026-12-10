"""Unit tests verifying Point-in-Time (PIT) bitemporal alignment and publication lag enforcement."""

from __future__ import annotations

import pandas as pd
import pandera as pa
import pytest

from data_pit.connectors import SyntheticPITDataGenerator
from data_pit.pit_database import PITDatabase
from data_pit.schemas import validate_macro_vintages


def test_macro_revision_does_not_leak_backward() -> None:
    """Verify that macro revisions published after date t never appear on date t."""
    vintages = pd.DataFrame(
        [
            # Initial release of Jan 2023 PAYEMS on Feb 5, 2023 -> 150,000
            {
                "series_id": "PAYEMS",
                "observation_date": "2023-01-01",
                "realtime_start": "2023-02-05",
                "realtime_end": "2023-03-04",
                "value": 150_000.0,
            },
            # Revised release of Jan 2023 PAYEMS on Mar 5, 2023 -> 155,000
            {
                "series_id": "PAYEMS",
                "observation_date": "2023-01-01",
                "realtime_start": "2023-03-05",
                "realtime_end": "2099-12-31",
                "value": 155_000.0,
            },
        ]
    )

    with PITDatabase(":memory:") as db:
        db.ingest_macro_vintages(vintages)

        trading_dates = pd.to_datetime(
            ["2023-01-20", "2023-02-04", "2023-02-05", "2023-02-20", "2023-03-04", "2023-03-05", "2023-03-10"]
        )
        panel = db.get_pit_macro_panel(["PAYEMS"], trading_dates)

        # Before initial publication date -> must be NaN (publication lag enforced)
        assert pd.isna(panel.loc[pd.Timestamp("2023-01-20"), "PAYEMS"])
        assert pd.isna(panel.loc[pd.Timestamp("2023-02-04"), "PAYEMS"])

        # Between initial release and revision -> must equal initial release (150,000)
        assert panel.loc[pd.Timestamp("2023-02-05"), "PAYEMS"] == pytest.approx(150_000.0)
        assert panel.loc[pd.Timestamp("2023-02-20"), "PAYEMS"] == pytest.approx(150_000.0)
        assert panel.loc[pd.Timestamp("2023-03-04"), "PAYEMS"] == pytest.approx(150_000.0)

        # On and after revision date -> must equal revised value (155,000)
        assert panel.loc[pd.Timestamp("2023-03-05"), "PAYEMS"] == pytest.approx(155_000.0)
        assert panel.loc[pd.Timestamp("2023-03-10"), "PAYEMS"] == pytest.approx(155_000.0)


def test_macro_vintage_snapshot_reconstructs_historical_truth() -> None:
    """Verify get_macro_vintage_snapshot returns only vintages known on as_of_date."""
    vintages = pd.DataFrame(
        [
            {
                "series_id": "CPIAUCSL",
                "observation_date": "2023-01-01",
                "realtime_start": "2023-02-14",
                "realtime_end": "2023-04-11",
                "value": 300.0,
            },
            {
                "series_id": "CPIAUCSL",
                "observation_date": "2023-01-01",
                "realtime_start": "2023-04-12",
                "realtime_end": "2099-12-31",
                "value": 301.5,
            },
            {
                "series_id": "CPIAUCSL",
                "observation_date": "2023-02-01",
                "realtime_start": "2023-03-14",
                "realtime_end": "2099-12-31",
                "value": 302.0,
            },
        ]
    )

    with PITDatabase(":memory:") as db:
        db.ingest_macro_vintages(vintages)

        snap_mar = db.get_macro_vintage_snapshot("CPIAUCSL", "2023-03-20")
        assert len(snap_mar) == 2
        assert snap_mar.iloc[0]["value"] == pytest.approx(300.0)
        assert snap_mar.iloc[1]["value"] == pytest.approx(302.0)

        snap_apr = db.get_macro_vintage_snapshot("CPIAUCSL", "2023-04-15")
        assert snap_apr.iloc[0]["value"] == pytest.approx(301.5)


def test_schema_rejects_negative_publication_lag() -> None:
    """Verify schema validation fails if realtime_start precedes observation_date."""
    bad_vintages = pd.DataFrame(
        [
            {
                "series_id": "PAYEMS",
                "observation_date": "2023-02-01",
                "realtime_start": "2023-01-15",
                "realtime_end": "2099-12-31",
                "value": 150_000.0,
            }
        ]
    )
    with pytest.raises(pa.errors.SchemaError):
        validate_macro_vintages(bad_vintages)


def test_synthetic_bundle_ingests_and_builds_pit_dataset() -> None:
    """Verify end-to-end synthetic dataset ingestion and PIT panel assembly."""
    bundle = SyntheticPITDataGenerator(seed=42).generate(n_days=120)
    with PITDatabase(":memory:") as db:
        db.ingest_macro_vintages(bundle.macro_vintages)
        db.ingest_rates(bundle.rates)
        db.ingest_etfs(bundle.market_etfs)
        db.ingest_vol_indices(bundle.vol_indices)

        dataset = db.build_pit_dataset()
        assert len(dataset["rates"]) == 120
        assert set(["DGS2", "DGS5", "DGS10", "DGS30"]).issubset(dataset["rates"].columns)
        assert set(["PAYEMS", "CPIAUCSL", "DFF"]).issubset(dataset["macro_pit"].columns)
        # Ensure every release date is strictly <= trading_date
        for col in ["PAYEMS_release_date", "CPIAUCSL_release_date", "DFF_release_date"]:
            valid_rows = dataset["macro_pit"].dropna(subset=[col])
            assert (valid_rows[col] <= valid_rows.index).all()
