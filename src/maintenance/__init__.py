"""Incrementally cluster, verify and rank inferred personas."""

from copy import deepcopy

from .clustering import Cluster, assign_cluster, cosine_similarity, persona_text_for_embedding
from .evidence import compute_weight, merge_personas, verify_candidate


def maintain(previous, candidates, encoder, ask, ref_date, threshold=0.65, *, comparisons=None):
    """Rebuild clusters from saved personas before verifying new candidates."""
    items = previous + candidates
    if not items:
        return []
    texts = [persona_text_for_embedding(p) for p in items]
    embeddings = encoder.encode(texts, normalize_embeddings=True)
    clusters = []
    for i, (persona, embedding) in enumerate(zip(items, embeddings, strict=True)):
        cluster = assign_cluster(clusters, embedding, threshold)
        # A caller may want to inspect both the input state and the updated evidence.
        if i < len(previous):
            cluster.members.append(deepcopy(persona))
        else:
            verify_candidate(cluster.members, deepcopy(persona), ask, comparisons)

    maintained = [p for cluster in clusters for p in cluster.members]
    for persona in maintained:
        persona["weight"] = compute_weight(persona, ref_date)
    return sorted(maintained, key=lambda p: p["weight"], reverse=True)


__all__ = ["maintain", "Cluster", "cosine_similarity", "persona_text_for_embedding",
           "compute_weight", "merge_personas"]
