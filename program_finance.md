# autoresearch — finance

Autonomous ML research for financial prediction models.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `fin-mar11`). The branch `autoresearch/<tag>` must not already exist.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from `finance/autoresearch-integration`.
3. **Read the in-scope files**: The repo is small. Read these files for full context:
   - `README.md` — repository context.
   - `prepare_finance.py` — fixed constants, data prep, evaluation. **Do not modify.**
   - `train_finance.py` — the file you modify. Model hyperparameters, feature engineering, training.
4. **Verify data exists**: Check that `~/.cache/autoresearch_finance/data/` contains `train.parquet` and `val.parquet`. If not, tell the human to run `uv run prepare_finance.py`.
5. **Initialize results.tsv**: Create `results_finance.tsv` with just the header row.
6. **Confirm and go**.

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment runs on CPU (no GPU needed). The training script typically finishes in 10–60 seconds (LightGBM is fast on tabular data). You launch it as: `uv run train_finance.py`.

**What you CAN do:**
- Modify `train_finance.py` — this is the only file you edit. Everything is fair game: model type, hyperparameters, feature engineering, feature selection, ensemble methods, sample weighting, walk-forward CV strategy.

**What you CANNOT do:**
- Modify `prepare_finance.py`. It is read-only. It contains the fixed evaluation metric, data loading, and constants.
- Install new packages or add dependencies.
- Modify the evaluation function `evaluate_model`. The long/short Sharpe ratio is the ground-truth metric.

**The goal: maximize val_sharpe.** Higher is better. A Sharpe ratio > 1.0 annualized is excellent. Above 0.5 is good. Below 0 means the model is worse than random.

**CRITICAL GUARDRAILS:**
- **No lookahead bias**: Never use target columns or future data as features. The `date` column in features must always precede the target date.
- **Temporal ordering**: Train data is strictly before validation data. Do not shuffle across time boundaries.
- **The validation set is fixed**: `prepare_finance.py` pins the last 60 trading days as validation. This is the ground truth — do not try to change it.

**Memory** is a soft constraint. LightGBM is memory-efficient, but be cautious with very large feature matrices.

**Simplicity criterion**: Same as the original — simpler is better, all else being equal. A tiny Sharpe improvement from 50 lines of hacky feature engineering is probably not worth it. Dropping noise features and getting equal results is a win.

## Output format

Once the script finishes it prints a summary like this:

```
---
val_sharpe:       0.834521
val_hit_rate:     0.533333
val_avg_return:   0.042156
val_max_dd:       -0.034521
val_days:         60
cv_sharpe_mean:   0.712345
training_seconds: 12.3
total_seconds:    15.1
peak_memory_mb:   456.2
n_features:       20
model_type:       lightgbm_regressor
n_estimators:     187
train_rows:       38400
```

Extract the key metric: `grep "^val_sharpe:" run.log`

## Logging results

Log to `results_finance.tsv` (tab-separated).

Header and columns:

```
commit	val_sharpe	memory_mb	status	description
```

1. git commit hash (short, 7 chars)
2. val_sharpe achieved (e.g. 0.834521) — use 0.000000 for crashes
3. peak memory in MB (round to .0f) — use 0 for crashes
4. status: `keep`, `discard`, or `crash`
5. short text description

Example:

```
commit	val_sharpe	memory_mb	status	description
a1b2c3d	0.834521	456	keep	baseline
b2c3d4e	0.912345	460	keep	drop noise features
c3d4e5f	0.801234	455	discard	switch to classifier
d4e5f6g	0.000000	0	crash	bad feature column name
```

## The experiment loop

LOOP FOREVER:

1. Look at the git state: the current branch/commit we're on
2. Tune `train_finance.py` with an experimental idea
3. git commit
4. Run the experiment: `uv run train_finance.py > run.log 2>&1`
5. Read out the results: `grep "^val_sharpe:\|^peak_memory_mb:" run.log`
6. If grep is empty, check `tail -n 50 run.log` for the traceback and attempt a fix
7. Record in results_finance.tsv (do NOT commit the tsv)
8. If val_sharpe improved: keep the commit
9. If val_sharpe is equal or worse: git reset back
10. **NEVER STOP** — keep going until manually interrupted

**Timeout**: Experiments should take < 2 minutes. Kill anything over 5 minutes.

## Experiment ideas

Things to try, roughly ordered by expected impact:

**Feature selection** (high impact):
- Drop noise features (noise_feature_1/2/3) — they only add overfitting
- Identify and drop low-importance features
- Try subsets: sentiment-only, price-only, economic-only, then combinations
- Topic-specific sentiment features may be noisy — try dropping all 5 topic features
- Price structure features (gap, intraday_range, close_to_high) may or may not help

**Hyperparameters** (high impact):
- Tune num_leaves (try 15, 31, 63, 127)
- Tune learning_rate (try 0.01, 0.03, 0.05, 0.1)
- Tune n_estimators with early_stopping (200, 500, 1000)
- Regularization: reg_alpha, reg_lambda (try 0.01 to 10.0)
- min_child_samples (try 5, 10, 20, 50, 100)
- Tune subsample and colsample_bytree (0.5 to 1.0)

**Feature engineering** (medium impact):
- Feature interactions: sentiment × momentum, yield × sentiment
- Volatility-adjusted returns: return / volatility
- Rank features cross-sectionally (percentile within each day)
- Rolling z-scores of features
- Ratio features: positive_negative_ratio, sentiment/vol

**Model architecture** (medium impact):
- Try classifier vs regressor (MODEL_TYPE)
- Ensemble: train multiple models and average predictions
- Try different random seeds and average (reduces variance)

**Sample weighting** (low-medium impact):
- Recency weighting (RECENCY_WEIGHT=True, tune RECENCY_HALFLIFE)
- Higher weight for high-volatility periods
- Lower weight for outlier days

**Advanced** (lower priority, try if stuck):
- Custom loss function via LightGBM's objective parameter
- Two-stage model: first predict volatility, then direction
- Sector-aware features: relative sentiment within sector
- Non-linear transformations: log, sqrt, squared features
