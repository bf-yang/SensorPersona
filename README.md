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

Use **Python 3.10 or later**. The editable installation makes both command-line tools available and picks up changes to the source and prompts.

```bash
git clone https://github.com/bf-yang/SensorPersona.git
cd SensorPersona
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Set `OPENAI_API_KEY` in your shell to use the default chat model (`gpt-4.1`). The first run downloads [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) for local text embeddings.

<details>
<summary><strong>Use a local chat model</strong></summary>

SensorPersona supports OpenAI-compatible servers with JSON mode. If Ollama is serving Qwen2.5 locally, set the following variables in your current shell.

```bash
export OPENAI_BASE_URL=http://127.0.0.1:11434/v1
export OPENAI_API_KEY=local
```

Append `--model qwen2.5:latest` to each `python -m sensorpersona` command below.

</details>

## Usage

### Run the library example

The [sample file](examples/library.csv) contains four synthetic observations from two mornings at the library. Run the following command from the repository root.

```bash
python -m sensorpersona examples/library.csv -o output/personas.json
```

| What the phone recorded | What SensorPersona can infer |
| --- | --- |
| Library Wi-Fi at 9 a.m. on Monday and Tuesday. | **Routine** · Morning visits to the library. |
| “I prefer a quiet desk near a window.” | **Preference** · A quiet desk by a window. |

Open `output/personas.json` to inspect each characteristic, its supporting episodes and its temporal weight. Results can vary by model.

### Update a profile

The [second recording](examples/next_week.csv) follows the same user a week later. Pass the saved profile with `--previous`. The optional `--trace` file shows the contexts, episodes, candidates and comparisons behind the update.

```bash
python -m sensorpersona examples/next_week.csv \
  --previous output/personas.json \
  --trace output/trace.json -o output/updated.json
```

Use non-overlapping batches from one user in chronological order. The [pipeline guide](docs/pipeline.md) explains how to read the output and run both batches from Python.

### Prepare sensor logs

If your data comes from separate sensors, try the [sample session](examples/session) with location, Wi-Fi and speech logs. This step runs locally without a chat model.

```bash
sensorpersona-prepare examples/session -o output/cues.csv
```

The resulting CSV can replace the input in the first command. The [data guide](docs/processing.md) covers timestamps, supported columns, combining sessions and optional adapters for GPS, accelerometer and audio recordings.

> **Privacy** · The examples are synthetic. The chat service receives sensor cues, transcripts, optional background notes and inferred traits. Keep personal recordings, traces and profiles private.

## Code structure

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
