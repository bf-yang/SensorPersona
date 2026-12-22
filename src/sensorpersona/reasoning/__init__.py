"""Construct episodes within windows, then reason across the accumulated evidence."""

from .episodes import cited_records, construct_episodes, window_episodes
from .personas import infer_personas


def extract_multimodal_personas(windows, ask, knowledge="", *, trace=None):
    """Optionally retain the model inputs and the episodes before persona inference."""
    episodes = []
    for window, contexts in windows:
        if trace is not None:
            trace.setdefault("windows", []).append({"window": window, "contexts": contexts})
        episodes.extend(window_episodes(window, contexts, ask, knowledge))
    if trace is not None:
        trace["episodes"] = episodes
    return infer_personas(episodes, ask, knowledge)


__all__ = ["cited_records", "construct_episodes", "window_episodes",
           "infer_personas", "extract_multimodal_personas"]
