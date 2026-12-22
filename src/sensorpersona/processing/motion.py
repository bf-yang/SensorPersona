"""Batch accelerometer windows without cutting one at a CSV chunk boundary."""

from pathlib import Path

import numpy as np
import pandas as pd

from ..utils.io import read_table
from ..utils.timestamps import local_times

WINDOW_SAMPLES = 40
LABELS = ("still", "move")


def motion_windows(path, timezone, *, chunk_size=50_000):
    """Yield window starts and (batch, x/y/z, samples) arrays in recording order."""
    tail = None
    last = None
    columns = ["time", "x", "y", "z"]
    with read_table(path, usecols=columns, chunksize=chunk_size) as reader:
        for chunk in reader:
            chunk["time"] = local_times(chunk.time, timezone)
            if chunk.empty:
                continue
            overlaps = last is not None and chunk.time.iloc[0] < last
            if not chunk.time.is_monotonic_increasing or overlaps:
                raise ValueError("Accelerometer readings must be chronological")
            last = chunk.time.iloc[-1]
            frame = pd.concat([tail, chunk], ignore_index=True) if tail is not None else chunk
            stop = len(frame) // WINDOW_SAMPLES * WINDOW_SAMPLES
            tail = frame.iloc[stop:].copy()
            if not stop:
                continue
            samples = frame.iloc[:stop][["x", "y", "z"]].to_numpy(dtype=np.float32)
            if not np.isfinite(samples).all():
                raise ValueError("A motion window contains a missing or non-finite axis")
            starts = frame.time.iloc[:stop:WINDOW_SAMPLES].tolist()
            yield starts, samples.reshape(-1, WINDOW_SAMPLES, 3).transpose(0, 2, 1)


def motion_cues(path, predict, timezone, *, chunk_size=50_000):
    """Map a classifier's two logits per window to the original motion labels."""
    records = []
    for times, windows in motion_windows(path, timezone, chunk_size=chunk_size):
        for offset in range(0, len(times), 32):
            batch = windows[offset:offset + 32]
            scores = np.asarray(predict(batch))
            if scores.shape != (len(batch), 2) or not np.isfinite(scores).all():
                raise ValueError("Motion classifier must return two finite scores per window")
            for time, label in zip(times[offset:offset + 32], scores.argmax(axis=1)):
                records.append((time, LABELS[label]))
    if not records:
        raise ValueError("Accelerometer.csv has no complete 40-sample window")
    return pd.DataFrame(records, columns=["time", "motion_label"])


def torchscript_predictor(path):
    """Use a trusted, locally exported classifier. No training assets are bundled."""
    import torch

    model = torch.jit.load(str(Path(path)), map_location="cpu").eval()

    def predict(batch):
        with torch.inference_mode():
            return model(torch.from_numpy(batch).contiguous()).cpu().numpy()

    return predict
