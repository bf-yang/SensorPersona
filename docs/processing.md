# Preparing mobile sensor data

SensorPersona accepts a [cue CSV](../examples/library.csv) or separate logs
from one recording session. A *cue* is a timestamped observation such as
a place name, an activity label, a network connection or a transcribed
utterance. All examples here use synthetic data.

## From a session directory

After [installation](../README.md#setup), run the local preparation command.

```bash
sensorpersona-prepare examples/session -o output/cues.csv
```

This command reads the [example session](../examples/session) and writes a
sparse table. Six rows cover two minutes. A location and a Wi-Fi observation
at the same time stay on separate rows until synchronization. The command
does not call a chat model or require an API key. Choose a new output path
when running it again.

[The loader](../src/sensorpersona/processing/streams.py) recognizes the following
filenames. Use the streams available for the session. When both raw and
prepared logs exist for a modality, the prepared file takes precedence.

| Stream | Recording or prepared file | Values read |
| --- | --- | --- |
| Location | `LocationName.csv` | `location_name`, `speed`, nearby places |
| Motion | `Accelerometer_labeled_downsample.csv` or `Accelerometer_labeled.csv` | `label` or `motion_label` |
| Speech | `audio_log.csv` | `content`, `speaker`, `language`, `emotion`, `speech_type` |
| Connectivity | `Network.csv` | `type`, `isConnected`, `ssid`, `cellularGeneration` |
| Battery | `Battery.csv` | `batteryLevel`, `batteryState` |
| Display | `Brightness.csv` | `brightness` |
| Pedometer | `Pedometer.csv` | `steps` |

For the last four streams, a file ending in `_downsample.csv` (for example,
`Network_downsample.csv`) skips sampling. Otherwise the
[sampler](../src/sensorpersona/utils/timestamps.py) takes the reading nearest
each ten-second tick using `seconds_elapsed` or elapsed time since the first
reading. Ties favor the earlier reading. The same row is never repeated to
fill a gap.

## Timestamps and cue columns

Use one consistent clock for each user. The `time` column takes local
timestamps such as `2026-01-05 09:01:00` or integer Unix nanoseconds.
Use `--timezone Europe/Paris`, for example, to convert epoch readings
to the recording's local time. The default is `Asia/Hong_Kong`. A local
timestamp already expresses wall time and is left unchanged. Session
files can also use `time_cst` when `time` is absent. Preserve chronological
order across clock changes and avoid ambiguous local times.

If you already have cues, skip preparation. In the CSV supplied to
`sensorpersona`, use `motion_label` for motion and prefix the network fields
with `network_`, as in `network_ssid`. All other field names follow the
table above. Missing values stay empty. A single row can contain one
or several observations.

- **Places.** The optional fields are `supermarket`, `shopping_mall`,
  `convenience`, `marketplace`, `commercial`, `restaurant`, `bus_station` and
  `subway_station`. Proximity alone cannot establish a visit.
- **Speech.** Use one utterance per row. Set `speaker` to `USER` for the
  owner or `OTHER` for another voice. A `content_speaker` field beginning
  with `USER:` or `OTHER:` can supply both. Leave attribution empty if
  uncertain. Only a cited owner statement can establish an explicit claim.
- **Numeric readings.** Use consistent units across sessions. Synchronization
  averages numeric readings, including `steps`. Convert cumulative counters
  to interval counts first if your application needs step increments.
- **Knowledge.** Pass `--knowledge notes.txt` during inference for optional
  holiday dates or the meanings of local place names and Wi-Fi networks.
  The chat model receives the contents of this file.

## Optional raw sensor adapters

The adapters are independent. A precomputed cue CSV needs none of the
following services, media files or recognition models.

### GPS and nearby places

The [GPS adapter](../src/sensorpersona/processing/location.py) samples
`Location.csv` at one-minute intervals using `latitude` and `longitude`.
It requests a reverse-geocoded address and the nearest match for each
category within 200 meters. Set `GEOAPIFY_API_KEY` and pass `--geocode`
only with permission to send these coordinates to
[Geoapify](https://apidocs.geoapify.com/docs/places/). API usage may incur
charges. The prepared CSV excludes the raw coordinates. To keep coordinates
local, prepare `LocationName.csv` yourself.

### Accelerometer

The [motion adapter](../src/sensorpersona/processing/motion.py) reads
`Accelerometer.csv` in chunks. It forms non-overlapping windows of 40
consecutive `x`, `y`, `z` samples, equivalent to two seconds at 20 Hz. A
window can cross a file-reading chunk boundary. The incomplete final window
is discarded. Each complete window contributes one label at its start.

Install the motion dependencies with `python -m pip install -e ".[motion]"`.
Supply a trusted local TorchScript classifier with `--imu-model`. It must
accept a float32 tensor of shape `[batch, 3, 40]` and return scores of shape
`[batch, 2]` ordered as `still`, `move`. A training checkpoint containing
only weights is insufficient. A Python caller can instead pass a NumPy
scoring function as `predict_motion` to `load_session`. Match the training
sample rate and axis units before using a classifier.

### Audio

Install [FunASR](https://github.com/modelscope/FunASR) with `python -m pip install -e ".[audio]"`.
With FFmpeg on your path, use `--audio recording.wav`
and `--sensevoice /path/to/local/model` together. The [speech adapter](../src/sensorpersona/processing/speech.py)
uses a local [SenseVoiceSmall](https://github.com/FunAudioLLM/SenseVoice)
model compatible with FunASR. It decodes temporary 30-second clips and
timestamps each segment from the first `time` in `Microphone.csv`.
The times refer to clip starts and cannot locate individual words precisely.

Raw transcription does not identify the device owner. For speaker-aware
inference, provide an attributed `audio_log.csv` instead. No recordings,
voiceprints or model weights are included.

## Combining sessions

Run preparation separately for each recording. Pass several cue CSVs from
the **same user** in a single invocation to reason across them.

```bash
python -m sensorpersona examples/library.csv examples/next_week.csv -o output/combined.json
```

Use [incremental updates](../README.md#update-a-profile) when you already
have a saved profile. Never supply the same observations twice.
