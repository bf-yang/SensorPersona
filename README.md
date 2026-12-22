# SensorPersona

**SensorPersona: Inferring User Personas from Longitudinal Multimodal Mobile Sensor Streams with LLMs**

Bufang Yang, Lilin Xu, Yixuan Li, Xiaofan Jiang, and Zhenyu Yan · AAAI 2027

SensorPersona infers physical routines, psychosocial characteristics, and salient life experiences from mobile sensor cues. Each persona links back to the episodes that support it. As new observations arrive, the system merges matching evidence and updates the weight of each persona.

This compact implementation follows the camera-ready paper. It starts from timestamped cues after speech recognition, speaker attribution, activity recognition, and reverse geocoding. The prompts use record and episode IDs to make the evidence traceable. The repository includes no participant data or model weights.

## Quick start

Use Python 3.10 or later. Run these commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Set `OPENAI_API_KEY` in your environment. The default chat model is `gpt-4.1`. For a compatible endpoint that supports JSON mode, set `OPENAI_BASE_URL` and pass its model name with `--model`. The first run downloads `sentence-transformers/all-MiniLM-L6-v2` for local embedding.

The following example uses synthetic observations from two mornings.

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

The JSON contains the observation cutoff (`as_of`) and a list of `personas`. Each entry records its dimension, description, evidence, supporting episodes with source times, and temporal weight. The two visits can support a morning routine. The speaker's own statement can support a seating preference. Check generated descriptions against the cited episodes, since a model can overinterpret a cue even when its citation is valid.

## Input and updates

Use one CSV per user and batch. Each row needs a local `time` in `YYYY-MM-DD HH:MM:SS` format. Cues can arrive on separate rows. Leave unavailable fields empty.

| Cue | CSV columns |
| --- | --- |
| Place and motion | `location_name`, `motion_label`, `speed`, `steps` |
| Nearby places | `supermarket`, `shopping_mall`, `convenience`, `marketplace`, `commercial`, `restaurant`, `bus_station`, `subway_station` |
| Connectivity | `network_ssid`, `network_type`, `network_isConnected`, `network_cellularGeneration` |
| Device state | `batteryLevel`, `batteryState`, `brightness` |
| Speech | `speaker` (`USER` or `OTHER`) and `content`, or `content_speaker` with speaker labels, plus `language`, `emotion`, `speech_type` |

For an update, supply a later, non-overlapping batch from the same user. Each batch should span multiple windows to establish recurring behavior. Use `--knowledge` to supply an optional text file with local holidays, place names, or Wi-Fi network meanings.

```bash
python -m sensorpersona later.csv --previous output/personas.json -o output/updated.json
```

**Privacy.** The configured chat endpoint receives sensor cues, transcripts, any supplied knowledge, and persona descriptions. Use only data you have permission to process at that endpoint. Keep input and output files private.

## Method

1. [Context encoding](sensorpersona/encoding.py) aligns observations by minute. It compares adjacent contexts using embeddings of location, motion, Wi-Fi SSID, and nearby POI categories. A cosine similarity of at least 0.3 merges adjacent minutes within the same window.
2. [Hierarchical reasoning](sensorpersona/reasoning.py) constructs spatiotemporal and social episodes in eight-hour windows, then infers personas across windows. The [prompts](sensorpersona/prompts) ask the model to cite observed records and episodes by ID.
3. [Incremental maintenance](sensorpersona/maintenance.py) matches candidates to cluster centroids above 0.65 cosine similarity. Within each cluster, similar personas share evidence and conflicting personas retain separate weights. The weight is the number of supporting episodes multiplied by `exp(-age_in_days / 30)`, measured from the latest supporting episode to the batch cutoff.

## Citation

```bibtex
@inproceedings{yang2027sensorpersona,
  title     = {{SensorPersona}: Inferring User Personas from Longitudinal Multimodal Mobile Sensor Streams with {LLMs}},
  author    = {Yang, Bufang and Xu, Lilin and Li, Yixuan and Jiang, Xiaofan and Yan, Zhenyu},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
