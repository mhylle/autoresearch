"""
Data preparation for financial model autoresearch experiments.
Exports feature store data from the scalper's PostgreSQL database to local
parquet files, or generates synthetic financial data for testing.

Usage:
    python prepare_finance.py                          # synthetic data (default)
    python prepare_finance.py --from-db                # export from scalper DB
    python prepare_finance.py --tickers 200 --days 750 # larger synthetic dataset

Data is stored in ~/.cache/autoresearch_finance/.
"""

import os
import sys
import math
import time
import json
import argparse
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# ---------------------------------------------------------------------------
# Constants (fixed, do not modify)
# ---------------------------------------------------------------------------

TIME_BUDGET = 300        # training time budget in seconds (5 minutes)
VAL_DAYS = 60            # number of trading days for validation (pinned)

# Feature columns matching scalper's av_feature_store JSONB keys (Phase AV-9).
# These are the raw features; train_finance.py may engineer additional ones.
FEATURE_COLUMNS = [
    # Sentiment features (from av_news_sentiment + av_news_ticker_sentiment)
    "sentiment_mean_1d",
    "sentiment_mean_5d",
    "sentiment_momentum",
    "sentiment_dispersion",
    "sentiment_article_count_1d",
    "sentiment_relevance_weighted",
    "sentiment_positive_negative_ratio",
    # Topic-specific sentiment
    "sentiment_topic_earnings",
    "sentiment_topic_technology",
    "sentiment_topic_financial_markets",
    "sentiment_topic_economy_macro",
    "sentiment_topic_mergers_acquisitions",
    # Economic features (from av_economic_indicators)
    # Note: string features (economic_fed_rate_trend, economic_unemployment_trend,
    # economic_macro_regime) are encoded to numeric during export/generation.
    "economic_yield_curve_slope",
    "economic_fed_rate_trend",         # encoded: rising=1, flat=0, falling=-1
    "economic_cpi_momentum",
    "economic_unemployment_trend",     # encoded: rising=1, flat=0, falling=-1
    "economic_macro_regime",           # encoded: expansion=1, flat=0, contraction=-1
    # Price features (from av_equity_prices)
    "price_return_1d",
    "price_return_3d",
    "price_return_5d",
    "price_return_10d",
    "price_return_20d",
    "price_momentum",
    "price_volatility_20d",
    "price_sentiment_divergence",
    "price_range_20d",
    "price_volume_trend",
    "price_gap",
    "price_intraday_range",
    "price_close_to_high",
    # Cross-market features
    "cross_sector_sentiment",
    "cross_market_breadth_sentiment",
    # Noise features (synthetic only — agent should learn to drop these)
    "noise_feature_1",
    "noise_feature_2",
    "noise_feature_3",
]

TARGET_RETURN = "target_return_1d"    # next-day return (regression target)
TARGET_DIRECTION = "target_direction" # 1=up, 0=down (classification target)
META_COLUMNS = ["ticker", "date"]     # not features, used for grouping

# Long/short portfolio config for evaluation
LONG_SHORT_QUANTILE = 0.2  # top/bottom 20% for long/short portfolio

# Encoding maps for string-valued features from the scalper DB
TREND_ENCODING = {"rising": 1.0, "flat": 0.0, "falling": -1.0}
REGIME_ENCODING = {"expansion": 1.0, "flat": 0.0, "contraction": -1.0}

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "autoresearch_finance")
DATA_DIR = os.path.join(CACHE_DIR, "data")

# Scalper's PostgreSQL (used with --from-db)
# Local dev uses port 5436 (docker-compose.override.yml maps 5436:5432)
DB_CONFIG = {
    "host": os.environ.get("DB_HOST", "localhost"),
    "port": int(os.environ.get("DB_PORT", "5436")),
    "dbname": os.environ.get("DB_NAME", "scalper_db"),
    "user": os.environ.get("DB_USER", "scalper_user"),
    "password": os.environ.get("DB_PASSWORD", ""),
}

# ---------------------------------------------------------------------------
# Synthetic data generation
# ---------------------------------------------------------------------------

def generate_synthetic_data(n_tickers=100, n_days=500, seed=42):
    """
    Generate realistic synthetic financial data for testing.
    Feature names match the scalper's av_feature_store JSONB keys.

    Properties:
    - Cross-sectional predictability (some features predict relative returns)
    - Time-varying signal strength (regime changes)
    - Correlated and redundant features
    - Noise features with zero predictive power
    - Non-linear relationships (feature interactions)
    - Fat-tailed return distributions
    """
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range(end="2026-03-10", periods=n_days + 1)
    tickers = [f"T{i:04d}" for i in range(n_tickers)]

    sectors = [
        "Tech", "Health", "Finance", "Energy", "Consumer",
        "Industrial", "Materials", "Utilities", "RealEstate", "Telecom",
    ]
    ticker_sector = {t: sectors[i % len(sectors)] for i, t in enumerate(tickers)}

    # ----- Macro factors (shared across all tickers per day) -----
    macro_sentiment_raw = np.cumsum(rng.randn(n_days + 1) * 0.05)
    yield_10y = 4.0 + np.cumsum(rng.randn(n_days + 1) * 0.02)
    yield_2y = 3.5 + np.cumsum(rng.randn(n_days + 1) * 0.025)
    cpi = 3.0 + np.cumsum(rng.randn(n_days + 1) * 0.008)
    unemployment = 4.0 + np.cumsum(rng.randn(n_days + 1) * 0.003)
    market_factor = rng.randn(n_days + 1) * 0.01

    # Sector factors (10 sectors x n_days)
    sector_factors = {s: rng.randn(n_days + 1) * 0.005 for s in sectors}

    rows = []
    for i, ticker in enumerate(tickers):
        # ----- Ticker-specific parameters -----
        beta = 0.5 + rng.rand() * 1.5               # market beta
        alpha = (rng.rand() - 0.48) * 0.0003         # tiny daily alpha
        vol = 0.01 + rng.rand() * 0.02               # daily volatility
        sent_beta = (rng.rand() - 0.3) * 0.004       # sentiment signal strength
        sector = ticker_sector[ticker]

        # Ticker-level sentiment series (autocorrelated)
        raw_sent = np.zeros(n_days + 1)
        raw_sent[0] = rng.randn() * 0.3
        for d in range(1, n_days + 1):
            raw_sent[d] = 0.7 * raw_sent[d - 1] + 0.3 * rng.randn() * 0.3

        # Past returns (for lagged price features)
        past_returns = np.zeros(n_days + 1)
        for d in range(1, n_days + 1):
            past_returns[d] = (
                beta * market_factor[d]
                + sector_factors[sector][d]
                + alpha
                + vol * rng.standard_t(5) * 0.5
            )

        # Simulated prices for gap/range features
        prices = 100.0 * np.cumprod(1 + past_returns)

        for d in range(20, n_days):  # need 20 days lookback + 1 day forward
            f = {}
            f["ticker"] = ticker
            f["date"] = dates[d]

            # --- Sentiment features ---
            f["sentiment_mean_1d"] = raw_sent[d] + 0.2 * np.tanh(macro_sentiment_raw[d])
            sent_5d = np.mean(raw_sent[max(0, d - 4):d + 1])
            f["sentiment_mean_5d"] = sent_5d + 0.15 * np.tanh(np.mean(macro_sentiment_raw[max(0, d - 4):d + 1]))
            f["sentiment_momentum"] = f["sentiment_mean_1d"] - f["sentiment_mean_5d"]
            f["sentiment_dispersion"] = abs(rng.randn()) * 0.2 + 0.05
            f["sentiment_article_count_1d"] = max(0, int(rng.poisson(5)))
            f["sentiment_relevance_weighted"] = f["sentiment_mean_1d"] * 0.85 + rng.randn() * 0.08
            f["sentiment_positive_negative_ratio"] = max(0.1, 1.0 + f["sentiment_mean_1d"] * 0.4 + rng.randn() * 0.2)

            # --- Topic-specific sentiment ---
            for topic in ["earnings", "technology", "financial_markets", "economy_macro", "mergers_acquisitions"]:
                f[f"sentiment_topic_{topic}"] = f["sentiment_mean_1d"] * (0.5 + rng.rand() * 0.5) + rng.randn() * 0.15

            # --- Economic features ---
            f["economic_yield_curve_slope"] = yield_10y[d] - yield_2y[d]
            f["economic_fed_rate_trend"] = float(np.sign(yield_2y[d] - yield_2y[max(0, d - 20)]))
            f["economic_cpi_momentum"] = cpi[d] - cpi[max(0, d - 20)]
            f["economic_unemployment_trend"] = float(np.sign(unemployment[d] - unemployment[max(0, d - 20)]))
            ms = macro_sentiment_raw[d]
            f["economic_macro_regime"] = 1.0 if ms > 0.5 else (-1.0 if ms < -0.5 else 0.0)

            # --- Price features (lagged -- no lookahead) ---
            ret_window = past_returns[d - 19:d + 1]
            f["price_return_1d"] = past_returns[d]
            f["price_return_3d"] = float(np.sum(past_returns[d - 2:d + 1]))
            f["price_return_5d"] = float(np.sum(past_returns[d - 4:d + 1]))
            f["price_return_10d"] = float(np.sum(past_returns[d - 9:d + 1]))
            f["price_return_20d"] = float(np.sum(ret_window))
            f["price_momentum"] = f["price_return_5d"] / (abs(f["price_return_20d"]) + 1e-8)
            f["price_volatility_20d"] = float(np.std(ret_window) * np.sqrt(252))
            f["price_sentiment_divergence"] = f["sentiment_mean_1d"] - f["price_return_1d"] * 50

            # Price structure features
            price_window = prices[d - 19:d + 1]
            f["price_range_20d"] = float((price_window.max() - price_window.min()) / prices[d]) if prices[d] > 0 else 0.0
            f["price_volume_trend"] = float(np.sign(past_returns[d]) * (0.5 + rng.rand()))  # simulated
            f["price_gap"] = float(past_returns[d] * 0.3 + rng.randn() * 0.002)  # simulated open gap
            f["price_intraday_range"] = float(abs(rng.randn()) * vol * 2)
            f["price_close_to_high"] = float(0.5 + rng.randn() * 0.2)  # 0-1 range

            # --- Cross-market features ---
            f["cross_sector_sentiment"] = float(np.tanh(macro_sentiment_raw[d] * 0.5 + sector_factors[sector][d] * 20))
            f["cross_market_breadth_sentiment"] = 0.5 + 0.3 * np.tanh(macro_sentiment_raw[d])

            # --- Noise features (zero predictive power) ---
            f["noise_feature_1"] = rng.randn()
            f["noise_feature_2"] = rng.randn()
            f["noise_feature_3"] = rng.rand()

            # --- Target: next-day return ---
            regime_mult = 1.5 if ms < -0.5 else (0.8 if ms > 0.5 else 1.0)
            signal = (
                beta * market_factor[d + 1]
                + sector_factors[sector][d + 1]
                + sent_beta * 0.15 * f["sentiment_mean_1d"]
                + 0.0002 * f["price_momentum"]
                + 0.0003 * f["sentiment_mean_1d"] * f["price_momentum"]
                + alpha * 0.3
            )
            noise = vol * rng.standard_t(5) * 0.7 * regime_mult

            next_return = signal + noise
            f[TARGET_RETURN] = float(next_return)
            f[TARGET_DIRECTION] = 1 if next_return > 0 else 0

            rows.append(f)

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df


# ---------------------------------------------------------------------------
# Database export (from scalper's av_feature_store)
# ---------------------------------------------------------------------------

def _encode_categorical_features(df):
    """Encode string-valued features from the scalper DB to numeric."""
    # economic_fed_rate_trend: 'rising'→1, 'flat'→0, 'falling'→-1
    if "economic_fed_rate_trend" in df.columns and df["economic_fed_rate_trend"].dtype == object:
        df["economic_fed_rate_trend"] = df["economic_fed_rate_trend"].map(TREND_ENCODING).fillna(0.0)

    # economic_unemployment_trend: same encoding
    if "economic_unemployment_trend" in df.columns and df["economic_unemployment_trend"].dtype == object:
        df["economic_unemployment_trend"] = df["economic_unemployment_trend"].map(TREND_ENCODING).fillna(0.0)

    # economic_macro_regime: 'expansion'→1, 'flat'→0, 'contraction'→-1
    if "economic_macro_regime" in df.columns and df["economic_macro_regime"].dtype == object:
        df["economic_macro_regime"] = df["economic_macro_regime"].map(REGIME_ENCODING).fillna(0.0)

    return df


def export_from_db():
    """
    Export feature store + equity prices from scalper's PostgreSQL.
    Joins av_feature_store with av_equity_prices to build target variables.
    Encodes string-valued categorical features to numeric.
    """
    try:
        import psycopg2
        import psycopg2.extras
    except ImportError:
        print("ERROR: psycopg2 not installed. Run: pip install psycopg2-binary")
        print("Or use default synthetic mode for testing without DB.")
        sys.exit(1)

    print(f"Connecting to scalper DB at {DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['dbname']}...")
    conn = psycopg2.connect(**DB_CONFIG)

    query = """
    WITH prices_with_return AS (
        SELECT
            ticker,
            date,
            close,
            LEAD(close) OVER (PARTITION BY ticker ORDER BY date) AS next_close,
            (LEAD(close) OVER (PARTITION BY ticker ORDER BY date) - close)
                / NULLIF(close, 0) AS next_return
        FROM av_equity_prices
    )
    SELECT
        f.ticker,
        f.date,
        f.features,
        p.next_return AS target_return_1d,
        CASE WHEN p.next_return > 0 THEN 1 ELSE 0 END AS target_direction
    FROM av_feature_store f
    JOIN prices_with_return p ON f.ticker = p.ticker AND f.date = p.date
    WHERE p.next_return IS NOT NULL
      AND f.version = (SELECT MAX(version) FROM av_feature_store)
    ORDER BY f.date, f.ticker
    """

    # Check that required AV tables exist
    cur = conn.cursor()
    cur.execute("""
        SELECT table_name FROM information_schema.tables
        WHERE table_schema = 'public'
          AND table_name IN ('av_feature_store', 'av_equity_prices')
    """)
    existing_tables = {row[0] for row in cur.fetchall()}
    cur.close()

    missing = {"av_feature_store", "av_equity_prices"} - existing_tables
    if missing:
        conn.close()
        print(f"ERROR: Required tables not found: {missing}")
        print("The scalper AV collector daemon must run first to create tables and collect data.")
        print("In the scalper project, run: python -m main --mode collect-av")
        sys.exit(1)

    print("Querying feature store + prices...")
    df = pd.read_sql(query, conn)
    conn.close()

    if df.empty:
        print("ERROR: No data returned. Tables exist but are empty.")
        print("Run the scalper AV collector daemon to backfill data, then re-run this script.")
        sys.exit(1)

    # Expand JSONB features column into individual columns
    features_expanded = pd.json_normalize(df["features"])
    df = pd.concat([df.drop(columns=["features"]), features_expanded], axis=1)
    df["date"] = pd.to_datetime(df["date"])

    # Encode string-valued categorical features to numeric
    df = _encode_categorical_features(df)

    # Fill missing feature columns with NaN (DB may not have noise features)
    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            if col.startswith("noise_"):
                # Noise features are synthetic-only; fill with 0 for DB data
                df[col] = 0.0
            else:
                print(f"  Warning: feature '{col}' not found in DB, filling with NaN")
                df[col] = np.nan

    # Report any extra features in DB not in our list
    known = set(FEATURE_COLUMNS) | set(META_COLUMNS) | {TARGET_RETURN, TARGET_DIRECTION}
    extra = [c for c in df.columns if c not in known]
    if extra:
        print(f"  Extra DB features (available but not in FEATURE_COLUMNS): {extra}")

    print(f"Exported {len(df):,} rows, {df['ticker'].nunique()} tickers, "
          f"{df['date'].nunique()} trading days")
    return df


# ---------------------------------------------------------------------------
# Data storage and loading
# ---------------------------------------------------------------------------

def save_splits(df):
    """Split data temporally and save train/val parquet files."""
    os.makedirs(DATA_DIR, exist_ok=True)

    all_dates = sorted(df["date"].unique())
    n_dates = len(all_dates)

    if n_dates < VAL_DAYS + 20:
        print(f"ERROR: Need at least {VAL_DAYS + 20} trading days, got {n_dates}")
        sys.exit(1)

    # Pinned validation: last VAL_DAYS trading days
    val_cutoff = all_dates[-VAL_DAYS]
    train_df = df[df["date"] < val_cutoff].copy()
    val_df = df[df["date"] >= val_cutoff].copy()

    train_path = os.path.join(DATA_DIR, "train.parquet")
    val_path = os.path.join(DATA_DIR, "val.parquet")

    train_df.to_parquet(train_path, index=False)
    val_df.to_parquet(val_path, index=False)

    # Save metadata
    metadata = {
        "n_tickers": int(df["ticker"].nunique()),
        "n_train_days": int(train_df["date"].nunique()),
        "n_val_days": int(val_df["date"].nunique()),
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "date_range": [str(all_dates[0].date()), str(all_dates[-1].date())],
        "val_cutoff": str(val_cutoff.date() if hasattr(val_cutoff, 'date') else val_cutoff),
        "feature_columns": FEATURE_COLUMNS,
        "created_at": datetime.now().isoformat(),
    }
    with open(os.path.join(CACHE_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    print(f"Train: {len(train_df):,} rows ({train_df['date'].nunique()} days)")
    print(f"Val:   {len(val_df):,} rows ({val_df['date'].nunique()} days)")
    print(f"Saved to {DATA_DIR}")


# ---------------------------------------------------------------------------
# Runtime utilities (imported by train_finance.py)
# ---------------------------------------------------------------------------

def load_dataset(split="train"):
    """Load train or val dataset from parquet. Returns a DataFrame."""
    assert split in ("train", "val"), f"split must be 'train' or 'val', got '{split}'"
    path = os.path.join(DATA_DIR, f"{split}.parquet")
    if not os.path.exists(path):
        print(f"ERROR: {path} not found. Run prepare_finance.py first.")
        sys.exit(1)
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def get_feature_columns():
    """Return the list of available feature columns."""
    return list(FEATURE_COLUMNS)


# ---------------------------------------------------------------------------
# Evaluation (DO NOT CHANGE -- this is the fixed metric)
# ---------------------------------------------------------------------------

def evaluate_model(predict_fn, val_df, feature_cols=None):
    """
    Evaluate a model using a long/short dollar-neutral portfolio on the
    pinned validation set. This is the ground-truth metric.

    Args:
        predict_fn: callable(X: np.ndarray) -> np.ndarray of scores.
                    Higher score = more bullish prediction.
        val_df:     validation DataFrame (from load_dataset("val")).
        feature_cols: list of feature column names to pass to predict_fn.
                      Defaults to FEATURE_COLUMNS.

    Returns:
        dict with keys: sharpe, hit_rate, avg_return, max_dd, n_days
    """
    if feature_cols is None:
        feature_cols = FEATURE_COLUMNS

    X_val = val_df[feature_cols].values.astype(np.float32)
    y_val = val_df[TARGET_RETURN].values

    # Handle NaN in features (replace with 0 for prediction)
    X_clean = np.nan_to_num(X_val, nan=0.0)
    predictions = predict_fn(X_clean)

    # Build daily long/short portfolio
    daily_returns = []
    for date in sorted(val_df["date"].unique()):
        mask = val_df["date"].values == date
        day_preds = predictions[mask]
        day_returns = y_val[mask]

        n = len(day_preds)
        if n < 5:
            continue

        k = max(1, int(n * LONG_SHORT_QUANTILE))
        sorted_idx = np.argsort(day_preds)

        long_return = day_returns[sorted_idx[-k:]].mean()
        short_return = day_returns[sorted_idx[:k]].mean()

        # Dollar-neutral: long top quantile, short bottom quantile
        portfolio_return = (long_return - short_return) / 2.0
        daily_returns.append(portfolio_return)

    daily_returns = np.array(daily_returns)

    if len(daily_returns) < 5 or daily_returns.std() < 1e-10:
        return {
            "sharpe": 0.0,
            "hit_rate": 0.5,
            "avg_return": 0.0,
            "max_dd": 0.0,
            "n_days": len(daily_returns),
        }

    # Annualized Sharpe ratio
    sharpe = float(daily_returns.mean() / daily_returns.std() * math.sqrt(252))

    # Hit rate: fraction of days with positive portfolio return
    hit_rate = float((daily_returns > 0).mean())

    # Annualized average return
    avg_return = float(daily_returns.mean() * 252)

    # Maximum drawdown
    cumulative = np.cumprod(1 + daily_returns)
    peak = np.maximum.accumulate(cumulative)
    drawdown = (cumulative - peak) / peak
    max_dd = float(drawdown.min())

    return {
        "sharpe": sharpe,
        "hit_rate": hit_rate,
        "avg_return": avg_return,
        "max_dd": max_dd,
        "n_days": len(daily_returns),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare data for financial model autoresearch")
    parser.add_argument("--from-db", action="store_true",
                        help="Export from scalper's PostgreSQL instead of generating synthetic data")
    parser.add_argument("--tickers", type=int, default=100,
                        help="Number of synthetic tickers (default: 100)")
    parser.add_argument("--days", type=int, default=500,
                        help="Number of synthetic trading days (default: 500)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for synthetic data (default: 42)")
    args = parser.parse_args()

    print(f"Cache directory: {CACHE_DIR}")
    print()

    if args.from_db:
        print("Exporting from scalper database...")
        df = export_from_db()
    else:
        print(f"Generating synthetic data: {args.tickers} tickers, {args.days} days, seed={args.seed}")
        t0 = time.time()
        df = generate_synthetic_data(n_tickers=args.tickers, n_days=args.days, seed=args.seed)
        t1 = time.time()
        print(f"Generated {len(df):,} rows in {t1 - t0:.1f}s")

    print()
    save_splits(df)
    print()
    print("Done! Ready to train with: uv run train_finance.py")
