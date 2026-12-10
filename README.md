# `pit-rates-vol-quant` — Point-in-Time Multi-Asset Rates & Volatility Quant Engine

An end-to-end institutional quantitative research framework for forecasting **US Treasury realized volatility**, **yield curve dynamics**, and **tail risk** using strictly **Point-in-Time (PIT)** bitemporal data, hybrid **Econometrics + ML + Deep Learning** models, **Purged & Embargoed Walk-Forward Validation**, and **Mean-CVaR** portfolio optimization with **Square-Root Market Impact**.

---

## Architecture Overview

```text
ALFRED/FRED/Yahoo -> DuckDB Bitemporal PIT Storage (ASOF JOIN)
                  -> Econometric Features (Nelson-Siegel, HAR-RV, Macro Surprises, Amihud, SKEW/VIX)
                  -> Hybrid Models (Random Walk, HAR-RV, GARCH, Ridge, Monotonic/Quantile LightGBM, N-BEATS, PatchTST)
                  -> Purged & Embargoed Walk-Forward CV + Diebold-Mariano + Model Confidence Set + Leakage Audit
                  -> CVXPY Mean-CVaR Optimizer + Square-Root Market Impact Backtest
                  -> Daily GitHub Actions Paper Trading (SQLite Ledger) & Quarto Research Report
```

## Repository Structure

| Module | Responsibility |
| :--- | :--- |
| `configs/` | Centralized YAML configuration for data sources, publication lags, model hyperparameters, and backtest/market-impact parameters. |
| `data_pit/` | ALFRED/FRED/Yahoo connectors, Pandera integrity schemas, and DuckDB bitemporal `ASOF JOIN` engine. |
| `features/` | Strictly causal Nelson-Siegel term-structure factors, HAR realized volatility, PIT macro surprises, Amihud illiquidity, and tail-risk ratios. |
| `models/` | Unified `BaseForecaster` interface covering Fixed Benchmarks (`RandomWalk`, `HAR-RV`, `GARCH`), Hybrid ML (`Ridge`, `Monotonic LightGBM`, `Quantile LightGBM`), and PyTorch Deep Learning (`N-BEATS`, `PatchTST`). |
| `validation/` | Purged & Embargoed Walk-Forward CV, Newey-West/HLN Diebold-Mariano test, and Hansen-Lunde-Nason Model Confidence Set (MCS). |
| `backtest/` | CVXPY Rockafellar-Uryasev Mean-CVaR optimizer with $L_1$ turnover penalty, Square-Root Market Impact model, and Net-of-Cost Backtest engine. |
| `paper_trading/` | Idempotent daily signal & execution runner logging live signals, orders, and NAV to `paper_trading/ledger.sqlite`. |
| `reports/` | Automated figure generation (`reports/generate_figures.py`) and Quarto research paper (`reports/research_paper.qmd`). |
| `tests/` | Automated unit tests for PIT revision alignment, Future Perturbation zero-leakage audit ($< 10^{-12}$), and market impact math. |

---

## Quickstart

### 1. Install Dependencies (Python 3.11+)

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

### 2. Configure API Keys (Optional for Live Data)

Copy `.env.example` to `.env` and set your free FRED/ALFRED API key:

```bash
cp .env.example .env
```

> All unit tests, leakage audits, figure generation, and `--synthetic` paper-trading dry runs work completely offline using deterministic synthetic PIT fixtures.

### 3. Run Linting, Type Checks & Zero-Leakage Audit

```bash
ruff check .
mypy data_pit features models validation backtest paper_trading
pytest -v
```

### 4. Run Paper Trading Runner

```bash
# Offline synthetic dry-run
python -m paper_trading.runner --synthetic --dry-run

# Live execution (requires internet + optional FRED_API_KEY)
python -m paper_trading.runner
```

### 5. Generate Research Figures & Render Quarto Report

```bash
python -m reports.generate_figures
quarto render reports/research_paper.qmd
```

---

## Key Quality Guarantees

- **Zero Look-Ahead Bias:** Verified automatically by `tests/test_no_leakage.py` (`test_future_perturbation_zero_lookahead_bias`), which randomly perturbs all raw data strictly after date $T$ and asserts that every feature and model prediction at $T$ remains unchanged within $10^{-12}$.
- **Bitemporal Macro Alignment:** Verified by `tests/test_pit_alignment.py`, ensuring macroeconomic data revisions published after trading date $t$ never leak backward to date $t$.
- **Realistic Institutional Friction:** `tests/test_market_impact.py` verifies exact $\sqrt{Q / \text{ADV}}$ market impact scaling and Mean-CVaR simplex/turnover-penalty constraints.
