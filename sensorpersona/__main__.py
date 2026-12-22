"""Run SensorPersona on one chronological batch of cues from one user."""

import argparse
import json
from datetime import datetime
from pathlib import Path

from .encoding import MINUTE, encode_windows, synchronize
from .maintenance import maintain
from .reasoning import extract_multimodal_personas


def main():
    parser = argparse.ArgumentParser(prog="python -m sensorpersona", description=__doc__)
    parser.add_argument("input", type=Path, help="CSV of timestamped sensor cues")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output JSON state")
    parser.add_argument("--previous", type=Path, help="State from an earlier batch of the same user")
    parser.add_argument("--knowledge", type=Path, help="Text with local holidays and place or SSID meanings")
    parser.add_argument("--model", default="gpt-4.1", help="Chat model at the configured endpoint")
    args = parser.parse_args()

    if args.output.resolve() == args.input.resolve():
        parser.error("Choose a different path for the output and input")
    contexts = synchronize(args.input)
    as_of = (contexts.index.max() + MINUTE).to_pydatetime()
    knowledge = args.knowledge.read_text(encoding="utf-8") if args.knowledge else ""
    previous = []
    if args.previous:
        state = json.loads(args.previous.read_text(encoding="utf-8"))
        if contexts.index.min() < datetime.fromisoformat(state["as_of"]):
            parser.error("New observations overlap or precede the previous batch")
        previous = state["personas"]

    from openai import OpenAI
    from sentence_transformers import SentenceTransformer

    client = OpenAI()
    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    def ask(system_prompt, data):
        response = client.chat.completions.create(
            model=args.model,
            temperature=0,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
            ],
            response_format={"type": "json_object"},
        )
        choice = response.choices[0]
        if choice.finish_reason != "stop" or not choice.message.content:
            raise RuntimeError(f"Incomplete model response ({choice.finish_reason})")
        return json.loads(choice.message.content)

    windows = encode_windows(contexts, encoder)
    candidates = extract_multimodal_personas(windows, ask, knowledge)
    personas = maintain(previous, candidates, encoder, ask, as_of)
    result = {"as_of": str(as_of), "personas": personas}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(personas)} personas to {args.output}")


if __name__ == "__main__":
    main()
