"""Online nearest-centroid assignment for incoming persona embeddings."""

from dataclasses import dataclass, field

import numpy as np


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


def assign_cluster(clusters, embedding, threshold):
    """Use the nearest prior centroid only when its similarity exceeds the threshold."""
    scores = [cosine_similarity(embedding, cluster.centroid) for cluster in clusters]
    if not scores or max(scores) <= threshold:
        cluster = Cluster(embedding.copy())
        clusters.append(cluster)
    else:
        cluster = clusters[int(np.argmax(scores))]
    cluster.update_centroid(embedding)
    return cluster
