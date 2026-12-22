<h1 align="center">SensorPersona: Inferring User Personas from Longitudinal Multimodal Mobile Sensor Streams&nbsp;with&nbsp;LLMs</h1>

<p align="center">
  <a href="https://bf-yang.github.io/">Bufang&nbsp;Yang</a><sup>1</sup> &ensp;
  <a href="https://www.lilinxu.com/">Lilin&nbsp;Xu</a><sup>2</sup> &ensp;
  <a href="https://orcid.org/0009-0006-7024-6104">Yixuan&nbsp;Li</a><sup>1</sup> &ensp;
  <a href="https://fredjiang.com/">Xiaofan&nbsp;Jiang</a><sup>2</sup> &ensp;
  <a href="https://yanzhenyu.com/">Zhenyu&nbsp;Yan</a><sup>1</sup>
  <br>
  <sup>1</sup>&nbsp;The Chinese University of Hong Kong &emsp; <sup>2</sup>&nbsp;Columbia&nbsp;University
</p>

<p align="center">
  <img src="assets/teaser.png" width="590" alt="SensorPersona infers physical patterns, psychosocial characteristics, and life experiences from mobile sensor streams. A personal agent uses these personas to suggest weekend plans.">
</p>

Agent memory systems that rely on chat histories can miss behavioral patterns that users rarely describe in conversation. **SensorPersona** uses large language models to infer users’ routines, preferences, and life experiences from longitudinal mobile sensor streams. It combines location, motion, and speech cues across episodes of daily life to verify and update each persona as new evidence accumulates.

## 🔧&ensp;Setup

### Installation

Install SensorPersona and its data preparation tool with **Python 3.10 or later**.

```bash
git clone https://github.com/bf-yang/SensorPersona.git
cd SensorPersona
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Choose **one** model configuration below and run the examples in the same shell. Both options use [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) for local text embeddings. The first inference run downloads it automatically.

### Use a local model

Install [Ollama](https://ollama.com/download) and start the app or run `ollama serve` in a separate terminal. In your project shell, download [Qwen2.5](https://ollama.com/library/qwen2.5) and configure the local endpoint.

```bash
ollama pull qwen2.5:latest
export OPENAI_BASE_URL=http://127.0.0.1:11434/v1
export OPENAI_API_KEY=local
export MODEL=qwen2.5:latest
```

The OpenAI client requires a key value, which [local Ollama](https://docs.ollama.com/api/openai-compatibility#local-server-usage) ignores. You can also use another OpenAI-compatible server that supports Chat Completions with JSON object responses.

### Use a hosted model

To use the default OpenAI model, clear any local endpoint and enter your API key when prompted. The shell reads the key without displaying it.

```bash
unset OPENAI_BASE_URL
export MODEL=gpt-4.1
export OPENAI_API_KEY
printf 'OpenAI API key: '
read -rs OPENAI_API_KEY
```

> **Privacy** · A hosted model receives sensor observations, transcripts, optional background notes, and inferred traits. Use the synthetic examples below before working with personal recordings. Keep profiles and traces private.

## 🚀&ensp;Usage

### Build a user profile

The [library example](examples/library.csv) covers two mornings at the same library. It illustrates how a repeated activity and a single explicit statement can support different types of personas.

```bash
python -m sensorpersona examples/library.csv --model "$MODEL" -o output/personas.json
```

| Sensor evidence | Inferred persona |
| --- | --- |
| Library location and Wi-Fi at 9 a.m. on two consecutive days | The user tends to visit the library in the morning. |
| “I prefer a quiet desk near a window.” | The user prefers a quiet seat by a window. |

These are illustrative inferences. Open `output/personas.json` to inspect each persona, the episodes that support it, and a weight that reflects how often and how recently the evidence appeared.

### Update a profile

The [second recording](examples/next_week.csv) follows the same user a week later. Pass the saved profile with `--previous`. The optional `--trace` file shows the contexts, episodes, candidates and comparisons behind the update.

```bash
python -m sensorpersona examples/next_week.csv --model "$MODEL" \
  --previous output/personas.json \
  --trace output/trace.json -o output/updated.json
```

Use non-overlapping batches from one user in chronological order. The [pipeline guide](docs/pipeline.md) explains how to read the output and run both batches from Python.

### Use personas in an agent

The `personas` list is ranked by the frequency and recency of the supporting evidence. In the library example, the seating preference falls under `psychosocial`. An agent recommending a study space can retrieve candidate traits from this dimension and use the relevant descriptions without including transcripts in its prompt.

```python
import json
from pathlib import Path

profile = json.loads(Path("output/updated.json").read_text())
traits = [
    item["persona"] for item in profile["personas"]
    if item["dimension"] == "psychosocial"
]
print("\n".join(traits))
```

In the library example, a preference for a quiet desk by a window can guide seat selection. The morning visits provide separate evidence about when to suggest a study session.

<a name="using-your-own-sensor-data"></a>

## 📱&ensp;Sensor Data

The study used smartphone recordings. This release starts from exported sensor logs, so you can also incorporate compatible observations from a watch, fitness band, or wearable recorder. Data collection and device pairing take place in your recording app.

### Smartphone sensors

Export one recording session to a folder on your computer. Use the filenames below and include a `time` column in each file, for example `2026-01-05 09:00:00`. You can start with any subset of the streams. The [sample session](examples/session) contains location, Wi-Fi, and speech logs.

| Smartphone signal | Session file | Fields in addition to `time` |
| --- | --- | --- |
| Location | [`LocationName.csv`](examples/session/LocationName.csv) | `location_name`, `speed` |
| Wi-Fi and connectivity | [`Network.csv`](examples/session/Network.csv) | `ssid`, `type`, `isConnected`, `cellularGeneration` |
| Speech transcript | [`audio_log.csv`](examples/session/audio_log.csv) | `speaker`, `content`, `language`, `emotion` |
| Motion | `Accelerometer_labeled.csv` | `motion_label` or `label` |
| Step count | `Pedometer.csv` | `steps` |
| Battery | `Battery.csv` | `batteryLevel`, `batteryState` |
| Screen brightness | `Brightness.csv` | `brightness` |

Prepare the example locally, then run inference on the resulting CSV. To use your own recording, replace `examples/session` with your session folder. Only the second command calls the chat model.

```bash
sensorpersona-prepare examples/session -o output/phone.csv
python -m sensorpersona output/phone.csv --model "$MODEL" -o output/phone-profile.json
```

If you already have a single CSV like [`library.csv`](examples/library.csv), pass it directly to `python -m sensorpersona`. Use `network_ssid` for the Wi-Fi name and `motion_label` for activity. Leave missing observations blank. For raw recordings, see the adapters for [GPS coordinates](docs/processing.md#gps-and-nearby-places), [accelerometer samples](docs/processing.md#accelerometer), and [audio](docs/processing.md#audio).

### Wearables and multiple devices

For a watch or fitness band, export timestamped step counts or activity labels from the companion app. If you build your own collector, you can read steps through [Apple HealthKit](https://developer.apple.com/documentation/healthkit/hkquantitytypeidentifier/stepcount) or [Android Health Connect](https://developer.android.com/health-and-fitness/health-connect/read-data). Convert the readings to the columns in [`watch.csv`](examples/watch.csv).

| `time` | `motion_label` | `steps` |
| --- | --- | ---: |
| 2026-01-05 08:59:00 | move | 46 |
| 2026-01-05 09:00:00 | still | 0 |
| 2026-01-05 09:01:00 | still | 0 |

The synthetic watch recording captures movement just before the phone connects to the library Wi-Fi. Pass both files in the same run. SensorPersona aligns observations by minute, so the devices can sample at different rates.

```bash
python -m sensorpersona output/phone.csv examples/watch.csv \
  --model "$MODEL" --trace output/combined-trace.json -o output/combined-profile.json
```

- **Time alignment.** Use the same local clock for all files in a batch, or use Unix nanoseconds throughout and pass `--timezone` with the recording’s time zone. The default is `Asia/Hong_Kong`.
- **Step counts.** Use one source per interval. Convert cumulative totals to steps per minute before combining files. SensorPersona averages multiple numeric readings within a minute.
- **Wearable audio.** For smart glasses or a wearable recorder, supply a CSV with `time`, `speaker`, and `content`. Use `USER` for the wearer and `OTHER` for another speaker. Leave the speaker blank if unknown.

The `windows` array in `output/combined-trace.json` shows the contexts after alignment and compression. See the [data guide](docs/processing.md#aligning-phone-and-wearable-exports) for a Python example that converts a watch export and inspects the merged timeline before inference.

## 📂&ensp;Code Structure

| Module | Role |
| --- | --- |
| [processing/](src/sensorpersona/processing) | Load sensor logs, sample streams and align observations by minute. |
| [encoding.py](src/sensorpersona/encoding.py) | Compress adjacent contexts and preserve their time spans. |
| [reasoning/](src/sensorpersona/reasoning) | Construct episodes and verify that each inferred characteristic has supporting evidence. |
| [maintenance/](src/sensorpersona/maintenance) | Cluster personas, compare candidates and update temporal weights. |
| [prompts/](src/sensorpersona/prompts) | Read the four system prompts, their JSON formats and worked examples. |
| [utils/](src/sensorpersona/utils) | Handle timestamps, file I/O, embeddings and chat requests. |
| [pipeline.py](src/sensorpersona/pipeline.py) | Run a batch or update an existing profile from Python. |

Run the [offline tests](tests) with `python -m unittest discover -s tests`. They use synthetic observations and require no API key.

## 📖&ensp;Citation

```bibtex
@inproceedings{yang2027sensorpersona,
  title     = {{SensorPersona}: Inferring User Personas from Longitudinal
               Multimodal Mobile Sensor Streams with {LLMs}},
  author    = {Yang, Bufang and Xu, Lilin and Li, Yixuan and
               Jiang, Xiaofan and Yan, Zhenyu},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
