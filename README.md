<h2 align="center">SensorPersona: Inferring User Personas from Longitudinal<br>Multimodal Mobile Sensor Streams with LLMs</h2>

<p align="center">
  <strong><a href="https://icsl.ee.columbia.edu/sensorpersona-inferring-user-personas-from-longitudinal-multimodal-mobile-sensor-streams-with-llms-accepted-to-aaai-2027/">AAAI 2027</a></strong>
</p>

<p align="center">
  Bufang&nbsp;Yang<sup>1</sup> &ensp;
  Lilin&nbsp;Xu<sup>2</sup> &ensp;
  Yixuan&nbsp;Li<sup>1</sup> &ensp;
  Xiaofan&nbsp;Jiang<sup>2</sup> &ensp;
  Zhenyu&nbsp;Yan<sup>1</sup>
  <br>
  <sup>1</sup>&nbsp;The Chinese University of Hong Kong &emsp; <sup>2</sup>&nbsp;Columbia&nbsp;University
</p>

<p align="center">
  📄&nbsp;<a href="https://arxiv.org/abs/2604.06204">Preprint&nbsp;(v1)</a>&nbsp;&nbsp;&nbsp;&nbsp;🚀&nbsp;<a href="#quick-start">Quick&nbsp;start</a> &emsp;
  💬&nbsp;<a href="sensorpersona/prompts">Prompts</a>&nbsp;&nbsp;&nbsp;&nbsp;📚&nbsp;<a href="#citation">Citation</a>
</p>

<p align="center">
  <img src="assets/teaser.png" width="590" alt="SensorPersona infers physical patterns, psychosocial characteristics, and life experiences from mobile sensor streams. A personal agent uses these personas to suggest weekend plans.">
</p>

**SensorPersona** infers user personas from longitudinal mobile sensor streams. It links routines, preferences, and life experiences to the episodes that support them and updates each persona as new evidence arrives.

We evaluated SensorPersona on **1,580 hours** of smartphone data from 20 participants across 17 cities. It improved persona extraction recall by up to **31.4%** over prior methods.

## How it works

| Stage | What the system does |
| --- | --- |
| [Context encoding](sensorpersona/encoding.py) | Aligns cues by minute and merges adjacent contexts when the cosine similarity of their MiniLM embeddings reaches 0.3. |
| [Persona reasoning](sensorpersona/reasoning.py) | Constructs spatiotemporal and social episodes in eight-hour windows, then identifies recurring behaviors and explicit statements across episodes. |
| [Persona maintenance](sensorpersona/maintenance.py) | Matches candidates to cluster centroids above 0.65 cosine similarity. It merges supporting evidence for similar personas and retains conflicting ones separately. |

## Quick start

The release starts with timestamped cues such as recognized speech, motion labels, and place names. The example below uses synthetic data. The repository excludes participant recordings and profiles.

### 1. Install

Use Python 3.10 or later.

```bash
git clone https://github.com/bf-yang/SensorPersona.git
cd SensorPersona
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Set `OPENAI_API_KEY` in your shell. The default chat model is `gpt-4.1`. The first run downloads [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) for local embedding.

### 2. Infer personas

```bash
cat > cues.csv <<'EOF'
time,location_name,motion_label,network_ssid,batteryLevel,speaker,content
2026-01-05 09:00:00,Library,still,LibraryNet,0.88,,
2026-01-05 09:01:00,Library,still,LibraryNet,0.86,USER,I prefer a quiet desk near a window.
2026-01-06 09:00:00,Library,still,LibraryNet,0.83,,
2026-01-06 09:01:00,Library,still,LibraryNet,0.81,,
EOF
python -m sensorpersona cues.csv -o output/personas.json
```

In a run with Qwen2.5, the example produced two personas.

| Evidence | Inferred persona |
| --- | --- |
| Two morning visits on different days | Frequently visits the library. |
| “I prefer a quiet desk near a window.” | Prefers a quiet desk near a window. |

The output records each persona’s dimension, evidence, supporting episodes, source times, and weight. Review the cited episodes before using an inference. Different models can interpret the same observation differently.

### 3. Update with new evidence

Pass a later, non-overlapping batch for the same user. Each batch should span multiple windows to establish recurring behavior.

```bash
python -m sensorpersona later.csv --previous output/personas.json -o output/updated.json
```

Each persona’s weight is the count of its supporting episodes multiplied by `exp(-age_in_days / 30)`. The age is the time since the latest supporting episode, measured at the batch cutoff (`as_of`).

<details>
<summary><strong>CSV columns and optional context</strong></summary>

Use one CSV per user and batch. Each row needs a local `time` in `YYYY-MM-DD HH:MM:SS` format. Cues may arrive on separate rows. Leave missing values empty.

| Cue | CSV columns |
| --- | --- |
| Place and motion | `location_name`, `motion_label`, `speed`, `steps` |
| Nearby places | `supermarket`, `shopping_mall`, `convenience`, `marketplace`, `commercial`, `restaurant`, `bus_station`, `subway_station` |
| Connectivity | `network_ssid`, `network_type`, `network_isConnected`, `network_cellularGeneration` |
| Device state | `batteryLevel`, `batteryState`, `brightness` |
| Speech | `speaker` (`USER` or `OTHER`) and `content`, or `content_speaker` with speaker labels, plus `language`, `emotion`, `speech_type` |

Use `--knowledge` to supply a text file with local holidays, place names, or Wi-Fi network meanings.

</details>

<details>
<summary><strong>Use a local chat model</strong></summary>

For an OpenAI-compatible endpoint that supports JSON mode, set `OPENAI_BASE_URL` and pass the served model name with `--model`. This example assumes Ollama is already serving Qwen2.5 locally.

```bash
OPENAI_BASE_URL=http://127.0.0.1:11434/v1 OPENAI_API_KEY=local \
  python -m sensorpersona cues.csv --model qwen2.5:latest -o output/personas.json
```

</details>

> **Privacy** — The chat endpoint receives sensor cues, transcripts, supplied knowledge, and persona descriptions. Use only data you have permission to process there. Keep input files and generated profiles private.

## Citation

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
