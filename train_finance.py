"""
Autoresearch financial model training script. Single-file, CPU-only.
Usage: uv run train_finance.py
"""

import os
import time
import resource
import warnings

import numpy as np
import pandas as pd
import lightgbm as lgb

# Suppress sklearn feature-name validation warnings (LightGBM predict path)
warnings.filterwarnings("ignore", message="X does not have valid feature names",
                        category=UserWarning)

from prepare_finance import (
    TIME_BUDGET,
    FEATURE_COLUMNS,
    TARGET_RETURN,
    TARGET_DIRECTION,
    load_dataset,
    evaluate_model,
)

# ---------------------------------------------------------------------------
# Hyperparameters (edit these directly, no CLI flags needed)
# ---------------------------------------------------------------------------

# Model type: "lightgbm_regressor", "lightgbm_classifier"
MODEL_TYPE = "lightgbm_regressor"

# LightGBM parameters
NUM_LEAVES = 31
MAX_DEPTH = -1             # -1 = no limit
LEARNING_RATE = 0.05
N_ESTIMATORS = 300
MIN_CHILD_SAMPLES = 20
SUBSAMPLE = 0.8
COLSAMPLE_BYTREE = 0.8
REG_ALPHA = 0.1            # L1 regularization
REG_LAMBDA = 1.0            # L2 regularization
MIN_SPLIT_GAIN = 0.0
SUBSAMPLE_FREQ = 1
NUM_THREADS = -1

# Feature selection: which features to use (subset of FEATURE_COLUMNS)
# Set to None to use all FEATURE_COLUMNS, or provide a list to filter.
USE_FEATURES = None  # e.g., ["sentiment_mean_1d", "price_momentum", ...]

# Walk-forward cross-validation (used within training for internal tuning)
WALK_FORWARD_FOLDS = 5

# Sample weighting
RECENCY_WEIGHT = False     # weight recent samples more heavily
RECENCY_HALFLIFE = 120     # halflife in trading days for exponential decay

# Early stopping
EARLY_STOPPING_ROUNDS = 30

# ---------------------------------------------------------------------------
# Feature engineering (edit this function to try new derived features)
# ---------------------------------------------------------------------------

def engineer_features(df):
    """
    Add derived features to the dataset. The agent should modify this
    function to try feature interactions, transformations, lags, etc.

    Input: DataFrame with FEATURE_COLUMNS + META_COLUMNS + TARGET columns
    Output: DataFrame with additional columns (new features)
    """
    # Example: uncomment or add your own derived features
    # df["sent_x_momentum"] = df["sentiment_mean_1d"] * df["price_momentum"]
    # df["vol_adjusted_return"] = df["price_return_1d"] / (df["volatility_20d"] + 1e-8)
    # df["yield_x_sentiment"] = df["yield_curve_slope"] * df["sentiment_mean_1d"]
    return df

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

t_start = time.time()
np.random.seed(42)

print("Loading data...")
train_df = load_dataset("train")
val_df = load_dataset("val")

print(f"Train: {len(train_df):,} rows, {train_df['ticker'].nunique()} tickers, "
      f"{train_df['date'].nunique()} days")
print(f"Val:   {len(val_df):,} rows, {val_df['ticker'].nunique()} tickers, "
      f"{val_df['date'].nunique()} days")

# Feature engineering
train_df = engineer_features(train_df)
val_df = engineer_features(val_df)

# Determine feature columns
feature_cols = list(USE_FEATURES) if USE_FEATURES else list(FEATURE_COLUMNS)

# Add any new columns created by engineer_features
# (columns not in META + TARGET + original FEATURE_COLUMNS)
reserved = {"ticker", "date", TARGET_RETURN, TARGET_DIRECTION, "sector"}
extra_cols = [c for c in train_df.columns
              if c not in reserved and c not in feature_cols and c not in FEATURE_COLUMNS]
if extra_cols:
    feature_cols.extend(extra_cols)
    print(f"Extra engineered features: {extra_cols}")

print(f"Using {len(feature_cols)} features: {feature_cols}")

# Prepare arrays
X_train = train_df[feature_cols].values.astype(np.float32)
X_val = val_df[feature_cols].values.astype(np.float32)

# Handle NaN
X_train = np.nan_to_num(X_train, nan=0.0)
X_val = np.nan_to_num(X_val, nan=0.0)

if MODEL_TYPE == "lightgbm_classifier":
    y_train = train_df[TARGET_DIRECTION].values
    y_val_for_fit = val_df[TARGET_DIRECTION].values
else:
    y_train = train_df[TARGET_RETURN].values
    y_val_for_fit = val_df[TARGET_RETURN].values

# Sample weights
sample_weight = None
if RECENCY_WEIGHT:
    n = len(y_train)
    # Exponential decay: most recent sample has weight 1.0
    decay = np.exp(np.log(0.5) / RECENCY_HALFLIFE * np.arange(n)[::-1])
    sample_weight = decay / decay.mean()
    print(f"Recency weighting: halflife={RECENCY_HALFLIFE} days, "
          f"min_weight={decay.min():.4f}, max_weight={decay.max():.4f}")

# ---------------------------------------------------------------------------
# Walk-forward CV on training data (internal quality check)
# ---------------------------------------------------------------------------

print(f"\nWalk-forward CV ({WALK_FORWARD_FOLDS} folds)...")
t_cv_start = time.time()

train_dates = sorted(train_df["date"].unique())
n_dates = len(train_dates)
fold_size = n_dates // (WALK_FORWARD_FOLDS + 1)

cv_sharpes = []
for fold in range(WALK_FORWARD_FOLDS):
    # Train on dates before fold boundary, test on next fold_size dates
    test_start_idx = (fold + 1) * fold_size
    test_end_idx = min(test_start_idx + fold_size, n_dates)
    if test_end_idx <= test_start_idx:
        break

    test_start_date = train_dates[test_start_idx]
    test_end_date = train_dates[test_end_idx - 1]

    fold_train_mask = train_df["date"] < test_start_date
    fold_test_mask = (train_df["date"] >= test_start_date) & (train_df["date"] <= test_end_date)

    X_fold_train = X_train[fold_train_mask.values]
    y_fold_train = y_train[fold_train_mask.values]
    fold_test_df = train_df[fold_test_mask].copy()

    if len(X_fold_train) < 100 or len(fold_test_df) < 50:
        continue

    fold_model = lgb.LGBMRegressor(
        num_leaves=NUM_LEAVES,
        max_depth=MAX_DEPTH,
        learning_rate=LEARNING_RATE,
        n_estimators=N_ESTIMATORS,
        min_child_samples=MIN_CHILD_SAMPLES,
        subsample=SUBSAMPLE,
        colsample_bytree=COLSAMPLE_BYTREE,
        reg_alpha=REG_ALPHA,
        reg_lambda=REG_LAMBDA,
        min_split_gain=MIN_SPLIT_GAIN,
        subsample_freq=SUBSAMPLE_FREQ,
        n_jobs=NUM_THREADS,
        verbose=-1,
    )
    fold_model.fit(X_fold_train, y_fold_train)

    fold_metrics = evaluate_model(fold_model.predict, fold_test_df, feature_cols)
    cv_sharpes.append(fold_metrics["sharpe"])
    print(f"  Fold {fold + 1}: sharpe={fold_metrics['sharpe']:.4f}, "
          f"hit_rate={fold_metrics['hit_rate']:.4f}, days={fold_metrics['n_days']}")

if cv_sharpes:
    cv_mean = np.mean(cv_sharpes)
    cv_std = np.std(cv_sharpes)
    print(f"  CV mean sharpe: {cv_mean:.4f} +/- {cv_std:.4f}")
else:
    cv_mean = 0.0
    print("  Warning: no CV folds completed")

t_cv = time.time() - t_cv_start
print(f"  CV time: {t_cv:.1f}s")

# ---------------------------------------------------------------------------
# Train final model on all training data
# ---------------------------------------------------------------------------

print("\nTraining final model...")
t_train_start = time.time()

if MODEL_TYPE == "lightgbm_classifier":
    model = lgb.LGBMClassifier(
        num_leaves=NUM_LEAVES,
        max_depth=MAX_DEPTH,
        learning_rate=LEARNING_RATE,
        n_estimators=N_ESTIMATORS,
        min_child_samples=MIN_CHILD_SAMPLES,
        subsample=SUBSAMPLE,
        colsample_bytree=COLSAMPLE_BYTREE,
        reg_alpha=REG_ALPHA,
        reg_lambda=REG_LAMBDA,
        min_split_gain=MIN_SPLIT_GAIN,
        subsample_freq=SUBSAMPLE_FREQ,
        n_jobs=NUM_THREADS,
        verbose=-1,
    )
    model.fit(
        X_train, y_train,
        sample_weight=sample_weight,
        eval_set=[(X_val, y_val_for_fit)],
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
                   lgb.log_evaluation(period=0)],
    )
    # Use probability of positive class as prediction score
    predict_fn = lambda X: model.predict_proba(X)[:, 1]
else:
    model = lgb.LGBMRegressor(
        num_leaves=NUM_LEAVES,
        max_depth=MAX_DEPTH,
        learning_rate=LEARNING_RATE,
        n_estimators=N_ESTIMATORS,
        min_child_samples=MIN_CHILD_SAMPLES,
        subsample=SUBSAMPLE,
        colsample_bytree=COLSAMPLE_BYTREE,
        reg_alpha=REG_ALPHA,
        reg_lambda=REG_LAMBDA,
        min_split_gain=MIN_SPLIT_GAIN,
        subsample_freq=SUBSAMPLE_FREQ,
        n_jobs=NUM_THREADS,
        verbose=-1,
    )
    model.fit(
        X_train, y_train,
        sample_weight=sample_weight,
        eval_set=[(X_val, y_val_for_fit)],
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
                   lgb.log_evaluation(period=0)],
    )
    predict_fn = model.predict

t_train = time.time() - t_train_start
print(f"Training time: {t_train:.1f}s")
print(f"Best iteration: {model.best_iteration_}")

# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------

importances = model.feature_importances_
importance_order = np.argsort(importances)[::-1]
print("\nTop 10 features by importance:")
for rank, idx in enumerate(importance_order[:10]):
    print(f"  {rank + 1:2d}. {feature_cols[idx]:35s} {importances[idx]:6d}")

# ---------------------------------------------------------------------------
# Evaluation on pinned validation set
# ---------------------------------------------------------------------------

print("\nEvaluating on validation set...")
metrics = evaluate_model(predict_fn, val_df, feature_cols)

# ---------------------------------------------------------------------------
# Final summary
# ---------------------------------------------------------------------------

t_end = time.time()
total_seconds = t_end - t_start
training_seconds = t_train + t_cv

# Peak memory (RSS)
peak_mem_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
peak_mem_mb = peak_mem_kb / 1024  # Linux reports in KB

print("\n---")
print(f"val_sharpe:       {metrics['sharpe']:.6f}")
print(f"val_hit_rate:     {metrics['hit_rate']:.6f}")
print(f"val_avg_return:   {metrics['avg_return']:.6f}")
print(f"val_max_dd:       {metrics['max_dd']:.6f}")
print(f"val_days:         {metrics['n_days']}")
print(f"cv_sharpe_mean:   {cv_mean:.6f}")
print(f"training_seconds: {training_seconds:.1f}")
print(f"total_seconds:    {total_seconds:.1f}")
print(f"peak_memory_mb:   {peak_mem_mb:.1f}")
print(f"n_features:       {len(feature_cols)}")
print(f"model_type:       {MODEL_TYPE}")
print(f"n_estimators:     {model.best_iteration_}")
print(f"train_rows:       {len(X_train)}")
