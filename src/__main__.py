"""Build or update a profile from one user's timestamped sensor cues."""

import argparse
import json
from pathlib import Path
from zoneinfo import ZoneInfoNotFoundError

from .pipeline import read_batch, run
from .utils.io import write_json


def main():
    parser = argparse.ArgumentParser(prog="sensorpersona", description=__doc__)
    parser.add_argument("input", type=Path, nargs="+", help="One or more cue CSVs for this batch")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output JSON profile")
    parser.add_argument("--previous", type=Path, help="A saved profile for the same user")
    parser.add_argument("--knowledge", type=Path, help="Place, Wi-Fi, and calendar notes")
    parser.add_argument("--model", default="gpt-4.1", help="Chat model served at the configured endpoint")
    parser.add_argument("--timezone", default="Asia/Hong_Kong", help="IANA zone for epoch timestamps")
    parser.add_argument("--trace", type=Path, help="Optional JSON with contexts, episodes and comparisons")
    args = parser.parse_args()

    inputs = [p.resolve() for p in args.input]
    if len(set(inputs)) != len(inputs):
        parser.error("Each cue CSV should appear only once")
    protected = set(inputs) | {p.resolve() for p in (args.previous, args.knowledge) if p}
    destinations = [p.resolve() for p in (args.output, args.trace) if p]
    if len(set(destinations)) != len(destinations) or protected.intersection(destinations):
        parser.error("Write the profile and trace to separate paths outside the input files")
    try:
        contexts = read_batch(args.input, timezone=args.timezone)
        knowledge = args.knowledge.read_text(encoding="utf-8") if args.knowledge else ""
        previous = json.loads(args.previous.read_text(encoding="utf-8")) if args.previous else None
        trace = {} if args.trace else None
        result = run(contexts, previous=previous, knowledge=knowledge, model=args.model, trace=trace)
        if args.trace:
            write_json(args.trace, trace)
        write_json(args.output, result)
    except (ValueError, OSError, ZoneInfoNotFoundError) as exc:
        parser.error(str(exc))
    print(f"Saved {len(result['personas'])} personas to {args.output}")


if __name__ == "__main__":
    main()
