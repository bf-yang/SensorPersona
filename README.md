<h2 align="center">[AAAI'27] SensorPersona: Inferring User Personas from<br>Longitudinal Multimodal Mobile Sensor Streams with LLMs</h2>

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
  <img src="assets/teaser.png" width="590" alt="SensorPersona infers physical patterns, psychosocial characteristics, and life experiences from mobile sensor streams. A personal agent uses these personas to suggest weekend plans.">
</p>

**SensorPersona** infers user personas from longitudinal mobile sensor streams. It links routines, preferences, and life experiences to the episodes that support them and updates each persona as new evidence arrives.

We evaluated SensorPersona on **1,580 hours** of smartphone data from 20 participants across 17 cities. It improved persona extraction recall by up to **31.4%** over prior methods.

## Quick start

Use **Python 3.10+** with an OpenAI API key or a local chat model.

```bash
git clone https://github.com/bf-yang/SensorPersona.git
cd SensorPersona
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Set `OPENAI_API_KEY` in your shell to use the default model (`gpt-4.1`). For a local model, see the instructions below. The first run downloads [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) for local text embeddings.

### Run the example

The [sample file](examples/library.csv) contains four synthetic records from two mornings at the library.

| What the phone recorded | What SensorPersona can infer |
| --- | --- |
| Library Wi-Fi at 9 a.m. on Monday and Tuesday. | **Routine** · Morning visits to the library. |
| “I prefer a quiet desk near a window.” | **Preference** · A quiet desk by a window. |

```bash
python -m sensorpersona examples/library.csv -o output/personas.json
```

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

<details>
<summary><strong>Use a local chat model</strong></summary>

For an OpenAI-compatible endpoint that supports JSON mode, set `OPENAI_BASE_URL` and pass the served model name with `--model`. This example assumes Ollama is already serving Qwen2.5 locally.

```bash
OPENAI_BASE_URL=http://127.0.0.1:11434/v1 OPENAI_API_KEY=local \
  python -m sensorpersona examples/library.csv --model qwen2.5:latest -o output/personas.json
```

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
