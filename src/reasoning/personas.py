"""Infer user characteristics across windows, verifying the evidence for each."""

from ..utils.models import load_system_prompt
from .episodes import cited_records


def supported(dimension, evidence):
    """Behavior needs recurrence. A direct statement can establish a preference or event."""
    recurring = len({episode["window"] for episode in evidence}) >= 2
    explicit = any(episode["explicit"] for episode in evidence)
    if dimension == "physical":
        return recurring
    if dimension == "experience":
        return explicit
    if dimension == "psychosocial":
        return recurring or explicit
    raise ValueError(f"Unknown persona dimension: {dimension}")


def infer_personas(episodes, ask, knowledge=""):
    """Attach the exact supporting episodes instead of model-generated timestamps."""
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
        if not supported(dimension, evidence):
            continue
        personas.append({
            "dimension": dimension,
            "persona": item["persona"],
            "evidence": item["evidence"],
            "episodes": evidence,
        })
    return personas
