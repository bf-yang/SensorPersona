"""Evidence deduplication, semantic verification and temporal relevance."""

import math
from datetime import datetime

from ..utils.models import load_system_prompt
from .clustering import persona_text_for_embedding


def compute_weight(persona, ref_date, stability_days=30):
    """Each distinct supporting episode contributes to the evidence count."""
    episodes = persona["episodes"]
    latest = max(datetime.fromisoformat(e["end"]) for e in episodes)
    t_days = max(0.0, (ref_date - latest).total_seconds() / 86400)
    return len(episodes) * math.exp(-t_days / stability_days)


def merge_personas(existing, incoming):
    """Keep the existing description and combine its supporting evidence."""
    episodes = existing["episodes"] + incoming["episodes"]
    unique = {(e["kind"], tuple(e["source_times"]), e["description"]): e for e in episodes}
    existing["episodes"] = sorted(unique.values(), key=lambda e: e["start"])
    if incoming["evidence"] not in existing["evidence"].split(" | "):
        existing["evidence"] += " | " + incoming["evidence"]


def verify_candidate(members, candidate, ask, comparisons=None):
    """Merge equivalent statements. Keep conflicting evidence independently addressable."""
    for member in members:
        answer = ask(load_system_prompt("relation"), {
            "PERSONA_A": persona_text_for_embedding(member),
            "PERSONA_B": persona_text_for_embedding(candidate),
        })
        relation = answer["relationship"]
        if relation not in {"similar", "conflict", "neutral"}:
            raise ValueError(f"Unknown relationship: {relation}")
        if comparisons is not None:
            comparisons.append({"existing": member["persona"], "incoming": candidate["persona"],
                                "relationship": relation})
        if relation == "similar":
            merge_personas(member, candidate)
            return
    members.append(candidate)
