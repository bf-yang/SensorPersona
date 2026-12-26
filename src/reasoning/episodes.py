"""Turn one window of contextual observations into source-linked episodic traces."""

from datetime import datetime

from ..utils.models import load_system_prompt

RECORDS_PER_CALL = 80


def cited_records(item, field, records):
    """Resolve one-based model citations against the exact input to this call."""
    ids = item.get(field)
    if not isinstance(ids, list) or not ids or any(
        type(i) is not int or not 1 <= i <= len(records) for i in ids
    ):
        raise ValueError(f"Invalid {field} in model response")
    return [records[i - 1] for i in sorted(set(ids))]


def construct_episodes(window, kind, records, ask, knowledge):
    """Assign short local IDs. Model citations resolve only within their source chunk."""
    if kind not in {"speech", "spatiotemporal"}:
        raise ValueError("Unknown episode kind")
    prompt = load_system_prompt(kind)
    speech = kind == "speech"
    start, end = ("time", "time") if speech else ("start", "end")
    for offset in range(0, len(records), RECORDS_PER_CALL):
        chunk = records[offset:offset + RECORDS_PER_CALL]
        response = ask(prompt, {
            "window": window,
            "knowledge": knowledge,
            "records": [
                dict(id=i, weekday=datetime.fromisoformat(r[start]).strftime("%A"), **r)
                for i, r in enumerate(chunk, 1)
            ],
        })
        for item in response["episodes"]:
            sources = cited_records(item, "source_ids", chunk)
            yield {
                "window": window,
                "kind": kind,
                "start": sources[0][start],
                "end": sources[-1][end],
                "source_times": [source[start] for source in sources],
                "description": item["description"],
                "cues": item["cues"],
                "explicit": speech and item.get("explicit") is True and any(
                    r.get("speaker", "").upper() == "USER" for r in sources
                ),
            }


def window_episodes(window, contexts, ask, knowledge=""):
    """Separate transcripts from the spatiotemporal view before prompting."""
    speech = [s for row in contexts for s in row.get("speech", [])]
    spatial = [
        {k: v for k, v in row.items() if k != "speech"}
        for row in contexts if row.keys() - {"start", "end", "speech"}
    ]
    yield from construct_episodes(window, "spatiotemporal", spatial, ask, knowledge)
    yield from construct_episodes(window, "speech", speech, ask, knowledge)
