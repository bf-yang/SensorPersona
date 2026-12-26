"""Recover timestamped speech cues from local SenseVoice transcriptions."""

import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from ..utils.io import read_table
from ..utils.timestamps import local_times

# SenseVoice emits language, emotion, event type and text normalization tokens.
_TOKEN = r"<\|([^|]+)\|>"
_SEGMENTS = re.compile(_TOKEN * 4 + r"(.*?)(?=<\||$)", re.DOTALL)


def parse_sensevoice_text(text):
    """Split multiple recognition segments without inventing speaker identities."""
    segments = []
    for language, emotion, event, _, content in _SEGMENTS.findall(text):
        content = " ".join(content.split())
        if content:
            segments.append(dict(language=language.strip(), emotion=emotion.strip(),
                                 speech_type=event.strip(), content=content))
    return segments


def transcribe_segments(paths, start, model, segment_seconds=30):
    """Anchor every utterance to its clip start using the microphone clock."""
    for i, path in enumerate(paths):
        timestamp = start + pd.Timedelta(seconds=i * segment_seconds)
        results = model.generate(input=str(path), cache={}, language="auto", use_itn=True,
                                 batch_size_s=60, merge_vad=True, merge_length_s=15)
        for result in results or []:
            for cue in parse_sensevoice_text(result.get("text", "")):
                yield dict(time=timestamp, **cue)


def audio_cues(audio_path, microphone_csv, model_dir, timezone):
    """Decode mono clips in a temporary directory and run a local recognizer."""
    from funasr import AutoModel

    if not Path(model_dir).is_dir():
        raise ValueError("Provide the directory of a local SenseVoiceSmall model")
    clock = read_table(microphone_csv, nrows=1)
    if clock.empty or "time" not in clock:
        raise ValueError("Microphone.csv must contain a recording start time")
    start = local_times(clock.time, timezone).iloc[0]
    model = AutoModel(model=str(model_dir), device="cpu", trust_remote_code=False,
                      disable_update=True)
    with TemporaryDirectory(prefix="sensorpersona-audio-") as directory:
        pattern = Path(directory) / "%08d.wav"
        subprocess.run([
            "ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(Path(audio_path).resolve()),
            "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-f", "segment",
            "-segment_time", "30", str(pattern),
        ], check=True)
        clips = sorted(Path(directory).glob("*.wav"))
        return pd.DataFrame(transcribe_segments(clips, start, model))
