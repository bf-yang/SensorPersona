"""Read independent sensor logs from one recording session into a sparse cue table."""

from pathlib import Path

import pandas as pd

from ..utils.io import read_table
from ..utils.timestamps import local_times, sample_nearest
from .location import geocode_locations
from .motion import motion_cues
from .speech import audio_cues
from .synchronization import POIS, SPEECH


# Prefer a prepared recording over the raw one. Reading both would double-count evidence.
DEVICE_STREAMS = {
    "Network": {
        "type": "network_type",
        "isConnected": "network_isConnected",
        "ssid": "network_ssid",
        "cellularGeneration": "network_cellularGeneration",
    },
    "Battery": {"batteryLevel": "batteryLevel", "batteryState": "batteryState"},
    "Brightness": {"brightness": "brightness"},
    "Pedometer": {"steps": "steps"},
}


def _load(path, timezone):
    df = read_table(path)
    clock = "time" if "time" in df else "time_cst"
    if clock not in df or df.empty:
        raise ValueError(f"{path.name} needs a nonempty time or time_cst column")
    df["time"] = local_times(df[clock], timezone)
    return df.sort_values("time", kind="stable").reset_index(drop=True)


def _select(frame, fields, filename):
    """Explicit projection keeps coordinates, device identifiers and other metadata out."""
    result = frame.filter(items=["time", *fields])
    if len(result.columns) == 1:
        raise ValueError(f"No recognized sensor fields in {filename}")
    return result.dropna(subset=list(result.columns[1:]), how="all")


def _device_tables(root, timezone):
    for name, mapping in DEVICE_STREAMS.items():
        prepared = root / f"{name}_downsample.csv"
        raw = root / f"{name}.csv"
        if prepared.is_file():
            frame = _load(prepared, timezone)
        elif raw.is_file():
            frame = sample_nearest(_load(raw, timezone), 10)
        else:
            continue
        aliases = {k: v for k, v in mapping.items() if v not in frame}
        yield _select(frame.rename(columns=aliases), mapping.values(), name)


def load_session(directory, *, timezone="Asia/Hong_Kong", geocode=False,
                 predict_motion=None, audio=None, sensevoice=None):
    """Collect the union of sensor times. Leave absent modalities unobserved."""
    root = Path(directory)
    if not root.is_dir():
        raise ValueError(f"Expected a recording directory: {root}")
    frames = list(_device_tables(root, timezone))
    named, gps = root / "LocationName.csv", root / "Location.csv"
    if named.is_file():
        frames.append(_select(_load(named, timezone), ["location_name", "speed", *POIS], named.name))
    elif gps.is_file():
        if not geocode:
            raise ValueError("Provide LocationName.csv or explicitly enable --geocode for Location.csv")
        frames.append(geocode_locations(_load(gps, timezone)))

    accelerometer = root / "Accelerometer.csv"
    for filename in ("Accelerometer_labeled_downsample.csv", "Accelerometer_labeled.csv"):
        if (root / filename).is_file():
            motion = _load(root / filename, timezone)
            if "motion_label" not in motion:
                motion = motion.rename(columns={"label": "motion_label"})
            frames.append(_select(motion, ["motion_label"], filename))
            break
    else:
        if accelerometer.is_file():
            if predict_motion is None:
                raise ValueError("Provide labeled motion or a classifier via --imu-model")
            frames.append(motion_cues(accelerometer, predict_motion, timezone))

    transcript = root / "audio_log.csv"
    if audio is not None:
        if sensevoice is None or not (root / "Microphone.csv").is_file():
            raise ValueError("Raw audio requires --sensevoice and a Microphone.csv clock")
        frames.append(audio_cues(audio, root / "Microphone.csv", sensevoice, timezone))
    elif transcript.is_file():
        frames.append(_select(_load(transcript, timezone), [*SPEECH, "speech_type"], transcript.name))

    valid = [frame for frame in frames if not frame.empty]
    if not valid:
        raise ValueError("No usable sensor streams found in the session directory")
    cues = pd.concat(valid, ignore_index=True, sort=False)
    return cues.sort_values("time", kind="stable").reset_index(drop=True)
