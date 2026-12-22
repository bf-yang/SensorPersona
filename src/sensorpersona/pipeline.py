"""Run the same pipeline from a notebook or the command line."""

from datetime import datetime

import pandas as pd

from .encoding import encode_windows
from .maintenance import maintain
from .processing import synchronize
from .processing.synchronization import MINUTE
from .reasoning import extract_multimodal_personas
from .utils.io import read_table
from .utils.models import ChatModel, load_encoder


def read_batch(paths, *, timezone="Asia/Hong_Kong"):
    """Align multiple sessions for one user on a single clock before windowing."""
    frames = [read_table(path) for path in paths]
    if not frames or any(frame.empty or "time" not in frame for frame in frames):
        raise ValueError("Every input must be a nonempty cue CSV with a time column")
    return synchronize(pd.concat(frames, ignore_index=True), timezone=timezone)


def run(contexts, *, previous=None, knowledge="", model="gpt-4.1", encoder=None,
        ask=None, trace=None):
    """Infer or update a profile from synchronized contexts for exactly one user.

    Pass a mutable dictionary as trace to inspect the evidence at each stage.
    Supplying both encoder and ask lets applications reuse already loaded models.
    """
    if contexts.empty or not contexts.index.is_monotonic_increasing:
        raise ValueError("Expected nonempty, chronological sensor contexts")
    if previous is not None and contexts.index.min() < datetime.fromisoformat(previous["as_of"]):
        raise ValueError("New observations overlap or precede the previous batch")
    cutoff = (contexts.index.max() + MINUTE).to_pydatetime()
    if ask is None:
        ask = ChatModel(model)
    if encoder is None:
        encoder = load_encoder()

    if trace is not None:
        trace.update(windows=[], comparisons=[])
    windows = encode_windows(contexts, encoder)
    candidates = extract_multimodal_personas(windows, ask, knowledge, trace=trace)
    if trace is not None:
        trace["candidates"] = candidates
    prior = previous["personas"] if previous is not None else []
    comparisons = trace["comparisons"] if trace is not None else None
    personas = maintain(prior, candidates, encoder, ask, cutoff, comparisons=comparisons)
    return {"as_of": str(cutoff), "personas": personas}
