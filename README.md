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

**SensorPersona** uses large language models to build and update user profiles from mobile sensor data. It combines location, motion, and speech cues over time to infer users’ routines, preferences, and life experiences.

## Setup

Use **Python 3.10 or later** to create a virtual environment and install the dependencies.

```bash
git clone https://github.com/bf-yang/SensorPersona.git
cd SensorPersona
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Set `OPENAI_API_KEY` in your shell to use the default chat model (`gpt-4.1`). SensorPersona downloads [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) on the first run and computes text embeddings locally.

<details>
<summary><strong>Use a local chat model</strong></summary>

SensorPersona also supports OpenAI-compatible servers with JSON mode. If Ollama is already serving Qwen2.5 locally, set these variables in your current shell.

```bash
export OPENAI_BASE_URL=http://127.0.0.1:11434/v1
export OPENAI_API_KEY=local
```

Append `--model qwen2.5:latest` to each `python -m sensorpersona` command below.

</details>

## Usage

Run SensorPersona on the [sample file](examples/library.csv), which contains four synthetic records from two mornings at the library.

```bash
python -m sensorpersona examples/library.csv -o output/personas.json
```

| What the phone recorded | What SensorPersona can infer |
| --- | --- |
| Library Wi-Fi at 9 a.m. on Monday and Tuesday. | **Routine** · Morning visits to the library. |
| “I prefer a quiet desk near a window.” | **Preference** · A quiet desk by a window. |

Open `output/personas.json` to see each inferred trait (`persona`) and the observations that support it (`evidence`). Results can vary by model.

<details>
<summary><strong>Update the profile the following week</strong></summary>

The [second sample](examples/next_week.csv) contains two more library visits by the same user. Pass the saved profile with `--previous` to update it.

```bash
python -m sensorpersona examples/next_week.csv \
  --previous output/personas.json -o output/updated.json
```

Use non-overlapping batches in chronological order. Each trait’s weight depends on how many episodes support it and how recently it was observed.

</details>

<details>
<summary><strong>Use your own data</strong></summary>

Start with timestamped cues such as place names, motion labels, and transcribed speech. Use one CSV per user and batch. Each row needs a local `time` in `YYYY-MM-DD HH:MM:SS` format. Cues may arrive on separate rows. Leave missing values empty.

| Cue | CSV columns |
| --- | --- |
| Place and motion | `location_name`, `motion_label`, `speed`, `steps` |
| Nearby places | `supermarket`, `shopping_mall`, `convenience`, `marketplace`, `commercial`, `restaurant`, `bus_station`, `subway_station` |
| Connectivity | `network_ssid`, `network_type`, `network_isConnected`, `network_cellularGeneration` |
| Device state | `batteryLevel`, `batteryState`, `brightness` |
| Speech | `speaker` (`USER` or `OTHER`) and `content`, or `content_speaker` with speaker labels, plus `language`, `emotion`, `speech_type` |

Use `--knowledge` to supply a text file with local holidays, place names, or Wi-Fi network meanings.

</details>

> **Privacy** · Both examples use synthetic data. The chat service receives sensor cues, transcripts, any extra context, and inferred traits. Only send data you have permission to share.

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
