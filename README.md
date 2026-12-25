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

Existing agent memory systems often infer user personas from chat histories and thus rely primarily on what users explicitly disclose. However, conversations capture only a partial view of users’ daily routines, mobility patterns, and social interactions.

**SensorPersona** uses large language models to infer and update user personas from longitudinal multimodal mobile sensor streams. By reasoning within and across episodes of daily life, it complements conversational memory with traceable evidence of users’ routines, preferences, and life experiences.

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

The [travel planning case study](examples/README.md) adapts Figures 5 and 6 of the paper. A user asks for a five-day Easter trip without specifying a preferred schedule, mode of transport, or walking constraints. Two weeks of synthetic sensor observations illustrate how a personal agent can account for all three.

### Build a user profile

In the [first week](examples/week_1.csv), station visits and onboard Wi-Fi suggest a rail commute. On two weekdays, the phone is on the lab network in the early afternoon and again late in the evening.

```bash
python -m sensorpersona examples/week_1.csv --model "$MODEL" -o output/personas.json
```

Each entry in `output/personas.json` links one user characteristic to its [supporting episodes](docs/pipeline.md#read-a-profile). A routine requires evidence across distinct time windows.

### Update a profile

In the [second week](examples/week_2.csv), the commute recurs and the user mentions a recent ankle sprain. Pass the first profile with `--previous` to incorporate the new evidence. Use chronological, non-overlapping batches from the same user.

```bash
python -m sensorpersona examples/week_2.csv --model "$MODEL" \
  --previous output/personas.json \
  --trace output/trace.json -o output/updated.json
```

Inspect `output/trace.json` to see which visits reinforce an existing routine and which statements support a new constraint. The [pipeline guide](docs/pipeline.md#python-example) also shows how to process both weeks in Python.

### Use personas in an agent

The [example planner](examples/plan_trip.py) receives the travel request and the inferred persona descriptions. It chooses a destination and cites the personas behind each day’s itinerary. The script resolves these citations locally and displays the number of supporting episodes.

```bash
python examples/plan_trip.py output/updated.json --model "$MODEL"
```

In Figure 6, the agent proposes three nights in Osaka and one in Kyoto, with a relaxed afternoon schedule, rail connections, and limited stair climbing. The example leaves these decisions to your model.

<a name="using-your-own-sensor-data"></a>

## 📱&ensp;Sensor Data

The study used smartphone recordings. This release starts from exported sensor logs, so you can also incorporate compatible observations from a watch, fitness band, or wearable recorder. Data collection and device pairing take place in your recording app.

### Smartphone sensors

Export one recording session to a folder on your computer. Use the filenames below and include a `time` column in each file, for example `2026-03-23 13:18:00`. You can start with any subset of the streams. The [sample session](examples/session) contains location, Wi-Fi, and speech logs from the station visit in week two.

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

If you already have a single CSV like [`week_1.csv`](examples/week_1.csv), pass it directly to `python -m sensorpersona`. Use `network_ssid` for the Wi-Fi name and `motion_label` for activity. Leave missing observations blank. For raw recordings, see the adapters for [GPS coordinates](docs/processing.md#gps-and-nearby-places), [accelerometer samples](docs/processing.md#accelerometer), and [audio](docs/processing.md#audio).

### Wearables and multiple devices

For a watch or fitness band, export timestamped step counts or activity labels from the companion app. If you build your own collector, you can read steps through [Apple HealthKit](https://developer.apple.com/documentation/healthkit/hkquantitytypeidentifier/stepcount) or [Android Health Connect](https://developer.android.com/health-and-fitness/health-connect/read-data). Convert the readings to the columns in [`watch.csv`](examples/watch.csv).

| `time` | `motion_label` | `steps` |
| --- | --- | ---: |
| 2026-03-23 13:17:00 | move | 28 |
| 2026-03-23 13:18:00 | still | 0 |
| 2026-03-23 13:19:00 | still | 0 |

Pass the prepared phone data and watch export in the same run. SensorPersona aligns observations by minute, so the devices can sample at different rates. This short excerpt is already included in `week_2.csv`. Run it separately to avoid counting it twice.

```bash
python -m sensorpersona output/phone.csv examples/watch.csv \
  --model "$MODEL" --trace output/combined-trace.json -o output/combined-profile.json
```

- **Time alignment.** Use the same local clock for all files in a batch, or use Unix nanoseconds throughout and pass `--timezone` with the recording’s time zone. The default is `Asia/Hong_Kong`.
- **Step counts.** Use one source per interval. Convert cumulative totals to steps per minute before combining files. SensorPersona averages multiple numeric readings within a minute.
- **Wearable audio.** For smart glasses or a wearable recorder, supply a CSV with `time`, `speaker`, and `content`. Use `USER` for the wearer and `OTHER` for another speaker. Leave the speaker blank if unknown.

The `windows` array in `output/combined-trace.json` shows the contexts after alignment and compression. See the [data guide](docs/processing.md#aligning-phone-and-wearable-exports) for a Python example that converts a watch export and inspects the merged timeline before inference.

## 📂&ensp;Code Structure

<pre>
SensorPersona/
├── <a href="src/sensorpersona">src/sensorpersona/</a>
│   ├── <a href="src/sensorpersona/__main__.py">__main__.py</a>             # Command-line interface
│   ├── <a href="src/sensorpersona/pipeline.py">pipeline.py</a>             # End-to-end inference
│   ├── <a href="src/sensorpersona/processing">processing/</a>             # Sensor preprocessing
│   │   ├── <a href="src/sensorpersona/processing/streams.py">streams.py</a>          # Log loading and sampling
│   │   ├── <a href="src/sensorpersona/processing/location.py">location.py</a>         # Reverse geocoding and nearby places
│   │   ├── <a href="src/sensorpersona/processing/motion.py">motion.py</a>           # Motion classification
│   │   ├── <a href="src/sensorpersona/processing/speech.py">speech.py</a>           # Audio transcription
│   │   └── <a href="src/sensorpersona/processing/synchronization.py">synchronization.py</a>  # Minute-level alignment
│   ├── <a href="src/sensorpersona/encoding.py">encoding.py</a>             # Context encoding and compression
│   ├── <a href="src/sensorpersona/reasoning">reasoning/</a>              # Hierarchical persona reasoning
│   │   ├── <a href="src/sensorpersona/reasoning/episodes.py">episodes.py</a>         # Episode construction
│   │   └── <a href="src/sensorpersona/reasoning/personas.py">personas.py</a>         # Inference across episodes
│   ├── <a href="src/sensorpersona/maintenance">maintenance/</a>            # Incremental persona updates
│   │   ├── <a href="src/sensorpersona/maintenance/clustering.py">clustering.py</a>       # Semantic clustering
│   │   └── <a href="src/sensorpersona/maintenance/evidence.py">evidence.py</a>         # Verification and temporal weighting
│   ├── <a href="src/sensorpersona/prompts">prompts/</a>                # LLM prompts and examples
│   └── <a href="src/sensorpersona/utils">utils/</a>                  # Model clients, timestamps, and file I/O
├── <a href="examples">examples/</a>                   # Travel planning case study
├── <a href="docs">docs/</a>                       # Data formats and pipeline guide
├── <a href="tests">tests/</a>                      # Offline tests
├── <a href="pyproject.toml">pyproject.toml</a>              # Package configuration
└── <a href="requirements.txt">requirements.txt</a>            # Python dependencies
</pre>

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
