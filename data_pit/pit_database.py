"""DuckDB bitemporal Point-in-Time (PIT) database with ASOF JOIN query engine."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from data_pit.schemas import (
    validate_macro_vintages,
    validate_market_etfs,
    validate_rates,
    validate_vol_indices,
)


class PITDatabase:
    """Bitemporal Point-in-Time database backed by DuckDB.

    Enforces strict separation between ``observation_date`` (the economic reference period)
    and ``realtime_start`` / ``realtime_end`` (when the vintage became known to the market).
    """

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = duckdb.connect(self.db_path)
        self._init_tables()

    def _init_tables(self) -> None:
        """Create bitemporal and market data tables if they do not exist."""
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS raw_macro_vintages (
                series_id VARCHAR NOT NULL,
                observation_date TIMESTAMP NOT NULL,
                realtime_start TIMESTAMP NOT NULL,
                realtime_end TIMESTAMP NOT NULL,
                value DOUBLE NOT NULL,
                PRIMARY KEY (series_id, observation_date, realtime_start)
            );
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS raw_rates (
                date TIMESTAMP NOT NULL,
                series_id VARCHAR NOT NULL,
                value DOUBLE NOT NULL,
                PRIMARY KEY (date, series_id)
            );
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS raw_market_etfs (
                date TIMESTAMP NOT NULL,
                ticker VARCHAR NOT NULL,
                open DOUBLE NOT NULL,
                high DOUBLE NOT NULL,
                low DOUBLE NOT NULL,
                close DOUBLE NOT NULL,
                adj_close DOUBLE NOT NULL,
                volume DOUBLE NOT NULL,
                PRIMARY KEY (date, ticker)
            );
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS raw_vol_indices (
                date TIMESTAMP NOT NULL,
                ticker VARCHAR NOT NULL,
                value DOUBLE NOT NULL,
                PRIMARY KEY (date, ticker)
            );
            """
        )

    def close(self) -> None:
        """Close the underlying DuckDB connection."""
        self.conn.close()

    def __enter__(self) -> PITDatabase:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def ingest_macro_vintages(self, df: pd.DataFrame) -> int:
        """Validate and upsert bitemporal macroeconomic vintage records."""
        validated = validate_macro_vintages(df)
        self.conn.register("_tmp_macro", validated)
        self.conn.execute(
            """
            INSERT OR REPLACE INTO raw_macro_vintages
            SELECT series_id, observation_date, realtime_start, realtime_end, value
            FROM _tmp_macro
            """
        )
        self.conn.unregister("_tmp_macro")
        return len(validated)

    def ingest_rates(self, df: pd.DataFrame) -> int:
        """Validate and upsert daily Treasury yield observations."""
        validated = validate_rates(df)
        self.conn.register("_tmp_rates", validated)
        self.conn.execute(
            """
            INSERT OR REPLACE INTO raw_rates
            SELECT date, series_id, value
            FROM _tmp_rates
            """
        )
        self.conn.unregister("_tmp_rates")
        return len(validated)

    def ingest_etfs(self, df: pd.DataFrame) -> int:
        """Validate and upsert daily ETF OHLCV observations."""
        validated = validate_market_etfs(df)
        self.conn.register("_tmp_etfs", validated)
        self.conn.execute(
            """
            INSERT OR REPLACE INTO raw_market_etfs
            SELECT date, ticker, open, high, low, close, adj_close, volume
            FROM _tmp_etfs
            """
        )
        self.conn.unregister("_tmp_etfs")
        return len(validated)

    def ingest_vol_indices(self, df: pd.DataFrame) -> int:
        """Validate and upsert daily volatility/tail-risk index observations."""
        validated = validate_vol_indices(df)
        self.conn.register("_tmp_vol", validated)
        self.conn.execute(
            """
            INSERT OR REPLACE INTO raw_vol_indices
            SELECT date, ticker, value
            FROM _tmp_vol
            """
        )
        self.conn.unregister("_tmp_vol")
        return len(validated)

    def get_macro_vintage_snapshot(
        self,
        series_id: str,
        as_of_date: str | pd.Timestamp,
    ) -> pd.DataFrame:
        """Reconstruct the complete historical macro series exactly as known on ``as_of_date``.

        Only vintages with ``realtime_start <= as_of_date`` are visible. For each
        ``observation_date``, the latest vintage published on or before ``as_of_date`` is kept.
        """
        as_of_ts = pd.Timestamp(as_of_date)
        query = """
            SELECT
                observation_date,
                realtime_start,
                value
            FROM raw_macro_vintages
            WHERE series_id = ?
              AND realtime_start <= ?
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY observation_date
                ORDER BY realtime_start DESC
            ) = 1
            ORDER BY observation_date ASC
        """
        return self.conn.execute(query, [series_id, as_of_ts]).df()

    def get_pit_macro_panel(
        self,
        series_ids: list[str],
        trading_dates: pd.DatetimeIndex | list[pd.Timestamp],
    ) -> pd.DataFrame:
        """Align bitemporal macro series to ``trading_dates`` using DuckDB ASOF JOIN.

        For each trading date ``t`` and macro series, selects the value of the most recent
        economic period (``observation_date``) already published on or before ``t`` using
        strictly the vintage active at date ``t`` (``realtime_start <= t``).
        """
        cal_df = pd.DataFrame({"trading_date": pd.to_datetime(trading_dates)})
        cal_df = cal_df.sort_values("trading_date").drop_duplicates()
        self.conn.register("_tmp_cal", cal_df)

        result = cal_df.copy()
        for series_id in series_ids:
            # First compute the bitemporal state at every distinct release event using ASOF semantics,
            # then ASOF JOIN each trading_date to the latest release event <= trading_date.
            query = """
                WITH release_dates AS (
                    SELECT DISTINCT realtime_start AS release_date
                    FROM raw_macro_vintages
                    WHERE series_id = ?
                ),
                latest_obs_per_release AS (
                    SELECT
                        r.release_date,
                        v.observation_date,
                        v.realtime_start,
                        v.value
                    FROM release_dates r
                    JOIN raw_macro_vintages v
                      ON v.series_id = ?
                     AND v.realtime_start <= r.release_date
                     AND v.realtime_end >= r.release_date
                    QUALIFY ROW_NUMBER() OVER (
                        PARTITION BY r.release_date
                        ORDER BY v.observation_date DESC, v.realtime_start DESC
                    ) = 1
                )
                SELECT
                    c.trading_date,
                    l.value AS macro_value,
                    l.observation_date AS macro_obs_date,
                    l.realtime_start AS macro_release_date
                FROM _tmp_cal c
                ASOF JOIN latest_obs_per_release l
                  ON c.trading_date >= l.release_date
                ORDER BY c.trading_date ASC
            """
            aligned = self.conn.execute(query, [series_id, series_id]).df()
            aligned = aligned.rename(
                columns={
                    "macro_value": series_id,
                    "macro_obs_date": f"{series_id}_obs_date",
                    "macro_release_date": f"{series_id}_release_date",
                }
            )
            result = result.merge(aligned, on="trading_date", how="left")

        self.conn.unregister("_tmp_cal")
        return result.set_index("trading_date")

    def build_pit_dataset(
        self,
        start_date: str | pd.Timestamp | None = None,
        end_date: str | pd.Timestamp | None = None,
        macro_series: list[str] | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Build point-in-time aligned tables for rates, vol indices, ETFs, and macro series."""
        where_clauses: list[str] = []
        params: list[object] = []
        if start_date is not None:
            where_clauses.append("date >= ?")
            params.append(pd.Timestamp(start_date))
        if end_date is not None:
            where_clauses.append("date <= ?")
            params.append(pd.Timestamp(end_date))
        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

        rates_long = self.conn.execute(
            f"SELECT date, series_id, value FROM raw_rates {where_sql} ORDER BY date",
            params,
        ).df()
        rates_wide = (
            rates_long.pivot(index="date", columns="series_id", values="value").sort_index()
            if not rates_long.empty
            else pd.DataFrame()
        )

        etfs_long = self.conn.execute(
            f"""
            SELECT date, ticker, open, high, low, close, adj_close, volume
            FROM raw_market_etfs {where_sql}
            ORDER BY date, ticker
            """,
            params,
        ).df()

        vol_long = self.conn.execute(
            f"SELECT date, ticker, value FROM raw_vol_indices {where_sql} ORDER BY date",
            params,
        ).df()
        vol_wide = (
            vol_long.pivot(index="date", columns="ticker", values="value").sort_index()
            if not vol_long.empty
            else pd.DataFrame()
        )

        # Build canonical trading calendar from rates and ETFs
        calendar_dates = pd.DatetimeIndex([])
        if not rates_wide.empty:
            calendar_dates = calendar_dates.union(pd.DatetimeIndex(rates_wide.index))
        if not etfs_long.empty:
            calendar_dates = calendar_dates.union(pd.DatetimeIndex(etfs_long["date"].unique()))
        calendar_dates = calendar_dates.sort_values()

        if macro_series is None:
            macro_series = [
                row[0]
                for row in self.conn.execute(
                    "SELECT DISTINCT series_id FROM raw_macro_vintages ORDER BY series_id"
                ).fetchall()
            ]

        macro_pit = (
            self.get_pit_macro_panel(macro_series, calendar_dates)
            if macro_series and len(calendar_dates) > 0
            else pd.DataFrame(index=calendar_dates)
        )

        # Align vol indices to calendar via causal forward-fill (never backfill)
        if not vol_wide.empty and len(calendar_dates) > 0:
            vol_wide = vol_wide.reindex(calendar_dates).ffill()

        return {
            "calendar": pd.DataFrame(index=calendar_dates),
            "rates": rates_wide.reindex(calendar_dates).ffill() if not rates_wide.empty else rates_wide,
            "vol_indices": vol_wide,
            "etfs": etfs_long,
            "macro_pit": macro_pit,
        }
