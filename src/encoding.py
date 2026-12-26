"""Synchronize sensor cues and compress adjacent one-minute contexts."""

from collections import Counter
from statistics import mean

import numpy as np
import pandas as pd

from .processing.synchronization import MINUTE, NUMERIC, POIS, synchronize

__all__ = ["synchronize", "build_multi_attr_texts", "merge_segment", "compress", "encode_windows"]


def build_multi_attr_texts(df):
    """Only location, motion, SSID and POI presence affect similarity."""
    def row_to_text(row):
        parts = []
        for key, label in (("location_name", "location"), ("motion_label", "motion"),
                           ("network_ssid", "ssid")):
            if pd.notna(row.get(key)):
                parts.append(f"{label}: {row[key]}")
        present = [col for col in POIS if pd.notna(row.get(col))]
        if present:
            parts.append("pois: " + ",".join(present))
        return " | ".join(parts)

    return df.apply(row_to_text, axis=1)


def merge_segment(segment):
    """Preserve a half-open time span, numeric means and categorical distributions."""
    merged = {"start": str(segment.index[0]), "end": str(segment.index[-1] + MINUTE)}
    for key in segment:
        values = segment[key].dropna().tolist()
        if not values:
            continue
        if key == "speech":
            merged[key] = [utterance for group in values for utterance in group]
        elif key in NUMERIC:
            merged[key] = round(mean(values), 4)
        else:
            counts = Counter(values)
            merged[key] = values[0] if len(counts) == 1 else {
                label: round(n / len(values), 4) for label, n in counts.items()
            }
    return merged


def compress(df, encoder, threshold=0.3):
    """Compare consecutive original rows, even when the previous pair merged."""
    texts = build_multi_attr_texts(df).tolist()
    unique = list(dict.fromkeys(text for text in texts if text))
    vectors = {}
    if unique:
        embeddings = encoder.encode(unique, batch_size=32, normalize_embeddings=True)
        vectors = dict(zip(unique, embeddings))

    start = 0
    for i in range(1, len(df)):
        a, b = texts[i - 1], texts[i]
        if a and b:
            similar = np.dot(vectors[a], vectors[b]) >= threshold
        else:
            similar = a == b
        if not similar or df.index[i] - df.index[i - 1] != MINUTE:
            yield merge_segment(df.iloc[start:i])
            start = i
    if len(df):
        yield merge_segment(df.iloc[start:])


def encode_windows(contexts, encoder, window_hours=8):
    """Cut at window boundaries so no merged span leaks into another window."""
    global_start = contexts.index.min()
    delta_seconds = (contexts.index - global_start).total_seconds()
    window_ids = (delta_seconds / (window_hours * 3600)).astype(int)
    for window_id, group in contexts.groupby(window_ids):
        start = global_start + pd.Timedelta(hours=int(window_id) * window_hours)
        yield str(start), list(compress(group, encoder))
