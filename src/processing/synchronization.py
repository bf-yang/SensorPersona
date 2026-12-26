"""Construct one-minute contexts from the union of observed sensor timestamps."""

import numpy as np
import pandas as pd

from ..utils.io import read_table
from ..utils.timestamps import local_times
from .location import CATEGORIES

POIS = tuple(CATEGORIES)
NUMERIC = ("brightness", "batteryLevel", "speed", "steps")
CATEGORICAL = ("location_name", "motion_label", "network_ssid", "network_type",
               "network_isConnected", "network_cellularGeneration", "batteryState",
               "language", "emotion", "speech_type", *POIS)
SPEECH = ("content_speaker", "content", "speaker", "language", "emotion")
MINUTE = pd.Timedelta(minutes=1)


def synchronize(path, *, timezone="Asia/Hong_Kong"):
    """Read one user's cue stream. Sparse rows from different sensors can coexist."""
    df = path.copy() if isinstance(path, pd.DataFrame) else read_table(path)
    if "time" not in df or df.empty:
        raise ValueError("Expected a nonempty cue CSV with a time column")
    df.index = pd.DatetimeIndex(local_times(df["time"], timezone))
    df = df.sort_index(kind="stable")
    minute = df.index.floor("min")
    contexts = pd.DataFrame(index=minute.unique())
    for key in NUMERIC:
        if key in df:
            values = pd.to_numeric(df[key], errors="raise")
            if not np.isfinite(values.dropna()).all():
                raise ValueError(f"Non-finite sensor reading in {key}")
            contexts[key] = values.groupby(minute).mean()

    for key in CATEGORICAL:
        if key in df:
            # The first observation breaks a tie between equally frequent labels.
            counts = df[key].groupby([minute, df[key]], sort=False).size()
            if not counts.empty:
                contexts[key] = counts.groupby(level=0).idxmax().str[1]

    speech = {}
    for t, row in df.reindex(columns=SPEECH).dropna(
        subset=["content_speaker", "content"], how="all"
    ).iterrows():
        record = row.dropna().to_dict()
        labeled = record.pop("content_speaker", None)
        if labeled:
            record["content"] = labeled
            if "speaker" not in record and labeled.startswith(("USER:", "OTHER:")):
                record["speaker"] = labeled.split(":", 1)[0]
        record["time"] = str(t)
        speech.setdefault(t.floor("min"), []).append(record)
    if speech:
        contexts["speech"] = pd.Series(speech)
    contexts = contexts.dropna(how="all")
    if contexts.empty:
        raise ValueError("No recognized sensor cues found")
    return contexts
