"""Generate an independent teaching dataset about digital record quality."""
import numpy as np
import pandas as pd


SEED = 2555042
WINDOWS = (7, 14, 30, 60, 100)
SIGNALS = ["queue_load", "format_drift", "feed_variation"]
NUMERIC = ["field_count", "submission_delay", "retry_count", "weekday"]
CATEGORICAL = ["entry_mode", "schema_version"]
TARGET = "needs_review"
TRAIN_END, VALIDATION_END = 840, 1020


def generate():
    rng = np.random.default_rng(SEED)
    days = pd.date_range("2022-01-01", periods=1360, freq="D")
    t = np.arange(len(days))
    shocks = rng.normal(size=(len(days), len(SIGNALS)))
    history = np.zeros_like(shocks)
    for i in range(1, len(days)):
        history[i] = np.array([0.82, 0.72, 0.58]) * history[i - 1] + 0.55 * shocks[i]
    history[:, 0] += 0.6 * np.sin(2 * np.pi * t / 35)
    history[:, 1] += 0.4 * np.cos(2 * np.pi * t / 90)
    history[:, 2] += 0.25 * np.sin(2 * np.pi * t / 7)

    positions = t[100:]
    record_days = days[positions]
    size = len(positions)
    mode = rng.choice(["manual", "form", "batch"], size, p=[0.27, 0.48, 0.25])
    version = rng.choice(["v1", "v2"], size)
    version[positions >= 1160] = rng.choice(["v2", "v3"], sum(positions >= 1160))
    fields = rng.integers(6, 20, size)
    delay = rng.lognormal(1.0, 0.55, size)
    retries = rng.poisson(0.7, size)
    load = np.array([history[i - 7:i, 0].mean() for i in positions])
    drift = np.array([history[i - 5:i, 1].mean() - history[i - 10:i - 5, 1].mean()
                      for i in positions])
    long_term = np.array([history[i - 30:i, 2].std() for i in positions])
    log_odds = (
        -3.7 + 0.9 * (mode == "manual") + 0.31 * delay + 0.55 * retries
        - 0.06 * (fields - 12) + 1.4 * load + 1.8 * drift + 0.85 * long_term
        + 0.35 * (version == "v3") + 0.3 * (positions >= 1100)
    )
    probability = 1 / (1 + np.exp(-log_odds))
    records = pd.DataFrame({
        "record_id": ["R%04d" % i for i in positions],
        "date": record_days,
        "entry_mode": mode,
        "schema_version": version,
        "field_count": fields.astype(float),
        "submission_delay": delay,
        "retry_count": retries.astype(float),
        "weekday": record_days.dayofweek,
        TARGET: rng.binomial(1, probability),
    })
    for col in ["entry_mode", "submission_delay", "field_count"]:
        records.loc[rng.random(size) < 0.055, col] = np.nan
    observed = history.copy()
    observed[rng.random(history.shape) < 0.04] = np.nan
    signals = pd.DataFrame(observed, columns=SIGNALS, index=days).rename_axis("date")
    return records, signals


def history_windows(dates, signals):
    calendar = signals.index
    if not calendar.equals(pd.date_range(calendar.min(), calendar.max(), freq="D")):
        raise ValueError("Signal calendar must contain one row per day in ascending order")
    date_index = pd.DatetimeIndex(dates)
    positions = calendar.get_indexer(date_index)
    longest = max(WINDOWS)
    if np.any(positions < longest):
        raise ValueError("Missing anchor date or insufficient history")
    values = signals[SIGNALS].to_numpy()
    windows = {}
    for length in WINDOWS:
        indexes = positions[:, None] - np.arange(length, 0, -1)
        timestamps = calendar.to_numpy()[indexes]
        anchors = date_index.to_numpy()
        assert np.all(timestamps < anchors[:, None]), "Future or same-day observation"
        assert np.all(timestamps[:, 0] == anchors - np.timedelta64(length, "D"))
        assert np.all(timestamps[:, -1] == anchors - np.timedelta64(1, "D"))
        windows[length] = values[indexes]
    return windows


def historical_aggregates(windows):
    columns = {}
    for length, series in windows.items():
        for i, signal in enumerate(SIGNALS):
            values = pd.DataFrame(series[:, :, i])
            for name, result in {
                "mean": values.mean(axis=1),
                "std": values.std(axis=1, ddof=0),
                "max": values.max(axis=1),
                "min": values.min(axis=1),
            }.items():
                columns[f"{signal}_{length}d_{name}"] = result
    return pd.DataFrame(columns)


def verify_history(records, signals, windows):
    """Perturb day t and every later observation at each split boundary."""
    for position in [0, TRAIN_END - 1, TRAIN_END, VALIDATION_END - 1,
                     VALIDATION_END, len(records) - 1]:
        anchor = records.date.iloc[position]
        modified = signals.copy()
        modified.loc[anchor:, SIGNALS] = 1e9
        check = history_windows([anchor], modified)
        for length in WINDOWS:
            np.testing.assert_array_equal(check[length][0], windows[length][position])
        expected = historical_aggregates({
            length: data[position:position + 1] for length, data in windows.items()
        })
        pd.testing.assert_frame_equal(historical_aggregates(check), expected)
