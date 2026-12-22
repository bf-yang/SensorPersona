"""Incremental centroid clustering, within-cluster verification and temporal weighting."""

import math
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from .reasoning import load_system_prompt


def persona_text_for_embedding(p):
    parts = [f"type: {p['dimension']}", f"persona: {p['persona']}"]
    if p.get("evidence"):
        parts.append(f"evidence: {p['evidence']}")
    return "\n".join(parts)


def cosine_similarity(v1, v2):
    norm1, norm2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(np.dot(v1, v2) / (norm1 * norm2))


@dataclass
class Cluster:
    centroid: np.ndarray
    members: list = field(default_factory=list)
    count: int = 0

    def update_centroid(self, embedding):
        # Every assignment contributes, including a candidate later merged as a duplicate.
        n = self.count
        self.centroid = (self.centroid * n + embedding) / (n + 1)
        self.count += 1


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


def maintain(previous, candidates, encoder, ask, ref_date, threshold=0.65):
    """Rebuild clusters from saved personas before verifying new candidates."""
    items = previous + candidates
    if not items:
        return []
    prompt = load_system_prompt("relation")
    texts = [persona_text_for_embedding(p) for p in items]
    embeddings = encoder.encode(texts, normalize_embeddings=True)
    clusters = []
    for i, (persona, emb) in enumerate(zip(items, embeddings)):
        scores = [cosine_similarity(emb, c.centroid) for c in clusters]
        if not scores or max(scores) <= threshold:
            cluster = Cluster(emb.copy())
            clusters.append(cluster)
        else:
            cluster = clusters[int(np.argmax(scores))]
        cluster.update_centroid(emb)
        if i < len(previous):
            cluster.members.append(persona)
            continue

        for member in cluster.members:
            answer = ask(prompt, {
                "PERSONA_A": persona_text_for_embedding(member),
                "PERSONA_B": texts[i],
            })
            relation = answer["relationship"]
            if relation == "similar":
                merge_personas(member, persona)
                break
            if relation not in {"conflict", "neutral"}:
                raise ValueError(f"Unknown relationship: {relation}")
        else:
            # Conflicting and unrelated personas keep independent evidence and weights.
            cluster.members.append(persona)

    maintained = [p for c in clusters for p in c.members]
    for p in maintained:
        p["weight"] = compute_weight(p, ref_date)
    return sorted(maintained, key=lambda p: p["weight"], reverse=True)
