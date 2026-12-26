"""Build a cue CSV from a session directory without invoking a chat model."""

import argparse
from pathlib import Path
from zoneinfo import ZoneInfoNotFoundError

from ..utils.io import output_file
from .motion import torchscript_predictor
from .streams import load_session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path, help="Directory containing one user's sensor logs")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Destination cue CSV")
    parser.add_argument("--timezone", default="Asia/Hong_Kong", help="IANA zone for epoch timestamps")
    parser.add_argument("--geocode", action="store_true",
                        help="Send sampled GPS coordinates to Geoapify using GEOAPIFY_API_KEY")
    parser.add_argument("--imu-model", type=Path, help="Trusted local TorchScript motion classifier")
    parser.add_argument("--audio", type=Path, help="Media file to transcribe with local FFmpeg and SenseVoice")
    parser.add_argument("--sensevoice", type=Path, help="Local SenseVoiceSmall model directory")
    args = parser.parse_args()
    if bool(args.audio) != bool(args.sensevoice):
        parser.error("Supply --audio and --sensevoice together")
    if args.output.exists():
        parser.error("Output already exists. Choose a new path to protect the recording.")
    try:
        predict = torchscript_predictor(args.imu_model) if args.imu_model else None
        cues = load_session(args.session, timezone=args.timezone, geocode=args.geocode,
                            predict_motion=predict, audio=args.audio, sensevoice=args.sensevoice)
        with output_file(args.output) as handle:
            cues.to_csv(handle, index=False)
    except (OSError, ValueError, ZoneInfoNotFoundError, ImportError, RuntimeError) as exc:
        parser.error(str(exc))
    print(f"Saved {len(cues)} cue rows to {args.output}")


if __name__ == "__main__":
    main()
