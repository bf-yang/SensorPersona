"""Model I/O shared by episode extraction, persona inference and verification."""

import json
from functools import lru_cache
from importlib.resources import files


@lru_cache(maxsize=4)
def load_system_prompt(name):
    if name not in {"spatiotemporal", "speech", "persona", "relation"}:
        raise ValueError(f"Unknown prompt: {name}")
    return files("sensorpersona").joinpath("prompts", f"{name}.md").read_text(encoding="utf-8").strip()


def load_encoder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


class ChatModel:
    """OpenAI-compatible JSON completion. Keep sensor data out of error messages."""

    def __init__(self, model, client=None):
        if client is None:
            from openai import OpenAI

            client = OpenAI()
        self.client = client
        self.model = model

    def __call__(self, system_prompt, data):
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(data, ensure_ascii=False, allow_nan=False)},
            ],
            response_format={"type": "json_object"},
        )
        choice = response.choices[0]
        if choice.finish_reason != "stop" or not choice.message.content:
            raise ValueError(f"Incomplete model response ({choice.finish_reason})")
        try:
            parsed = json.loads(choice.message.content)
        except json.JSONDecodeError:
            raise ValueError("The chat model did not return valid JSON") from None
        if not isinstance(parsed, dict):
            raise ValueError("Expected a JSON object from the chat model")
        return parsed
