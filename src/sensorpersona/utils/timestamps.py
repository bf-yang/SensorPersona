"""Normalize the sensor clock before grouping streams on local time."""

from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


def local_times(values: pd.Series, timezone: str) -> pd.Series:
    """Convert recorded Unix nanoseconds or local wall times without losing precision."""
    raw = values.astype("string").str.strip()
    if raw.isna().any() or raw.eq("").any():
        raise ValueError("A timestamp is missing")
    numbers = raw.str.fullmatch(r"-?\d+")
    if numbers.any():
        if not numbers.all() or not raw.str.fullmatch(r"\d{18,19}").all():
            raise ValueError("Use Unix nanoseconds or local dates, not mixed units")
        utc = pd.to_datetime(raw.astype("int64"), unit="ns", utc=True)
        return utc.dt.tz_convert(ZoneInfo(timezone)).dt.tz_localize(None)

    times = pd.to_datetime(raw, format="mixed")
    if times.isna().any() or not pd.api.types.is_datetime64_dtype(times.dtype):
        raise ValueError("Use local timestamps without missing values or UTC offsets")
    return times


def sample_nearest(frame: pd.DataFrame, seconds: int, *, from_first=False) -> pd.DataFrame:
    """Select the nearest reading to each sampling tick, with stable ties.

    Instead of scanning the whole recording per tick, find the two neighbors
    of each tick. Never duplicate one reading across a gap in the recording.
    """
    if frame.empty or seconds <= 0:
        raise ValueError("Expected a nonempty recording and a positive sampling interval")
    if "seconds_elapsed" in frame:
        elapsed = pd.to_numeric(frame["seconds_elapsed"], errors="raise").to_numpy(float)
    else:
        elapsed = (frame.time - frame.time.iloc[0]).dt.total_seconds().to_numpy()
    if not np.isfinite(elapsed).all() or elapsed[0] < 0 or (np.diff(elapsed) < 0).any():
        raise ValueError("Expected finite, nondecreasing elapsed seconds")
    origin = elapsed[0] if from_first else 0
    # A reading can win only for its neighboring grid points. This also
    # bounds memory when a recorder has been suspended for a long time.
    tick = np.floor((elapsed - origin) / seconds)
    targets = np.unique(np.concatenate([tick, tick + 1]))
    targets = origin + targets[targets <= tick[-1]] * seconds
    right = np.searchsorted(elapsed, targets).clip(max=len(frame) - 1)
    left = np.maximum(right - 1, 0)
    selected = np.where(targets - elapsed[left] <= elapsed[right] - targets, left, right)
    # Duplicate timestamps, like ties, resolve to the first recorded row.
    return frame.iloc[np.unique(np.searchsorted(elapsed, elapsed[selected]))].copy()
