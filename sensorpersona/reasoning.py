"""Construct episodic traces within windows, then reason across windows."""

from datetime import datetime
from pathlib import Path

PROMPTS = Path(__file__).with_name("prompts")
RECORDS_PER_CALL = 80


def load_system_prompt(name):
    return (PROMPTS / f"{name}.md").read_text(encoding="utf-8").strip()


def cited_records(item, field, records):
    """Resolve one-based model citations against the exact input to this call."""
    ids = item[field]
    if not isinstance(ids, list) or not ids or any(
        type(i) is not int or not 1 <= i <= len(records) for i in ids
    ):
        raise ValueError(f"Invalid {field} in model response")
    return [records[i - 1] for i in sorted(set(ids))]


def construct_episodes(window, kind, records, ask, knowledge):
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


def extract_multimodal_personas(windows, ask, knowledge=""):
    episodes = []
    for window, contexts in windows:
        speech = [s for row in contexts for s in row.get("speech", [])]
        spatial = [
            {k: v for k, v in row.items() if k != "speech"}
            for row in contexts if row.keys() - {"start", "end", "speech"}
        ]
        episodes.extend(construct_episodes(window, "spatiotemporal", spatial, ask, knowledge))
        episodes.extend(construct_episodes(window, "speech", speech, ask, knowledge))

    if not episodes:
        return []
    response = ask(load_system_prompt("persona"), {
        "knowledge": knowledge,
        "episodes": [dict(id=i, **e) for i, e in enumerate(episodes, 1)],
    })
    personas = []
    for item in response["personas"]:
        evidence = cited_records(item, "episode_ids", episodes)
        dimension = item["dimension"]
        if dimension not in {"physical", "psychosocial", "experience"}:
            raise ValueError(f"Unknown persona dimension: {dimension}")
        recurring = len({e["window"] for e in evidence}) >= 2
        explicit = any(e["explicit"] for e in evidence)
        if dimension == "physical" and not recurring:
            continue
        if dimension == "experience" and not explicit:
            continue
        if not (recurring or explicit):
            continue
        personas.append({
            "dimension": dimension,
            "persona": item["persona"],
            "evidence": item["evidence"],
            "episodes": evidence,
        })
    return personas
