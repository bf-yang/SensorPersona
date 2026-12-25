# From sensor cues to an updated profile

The [command-line entry point](../src/sensorpersona/__main__.py) and
[Python API](../src/sensorpersona/pipeline.py) use the same pipeline. Each
run processes a chronological batch for one user. There is no shared user
database or background service.

## Read a profile

A saved profile contains an `as_of` timestamp and a `personas` array.
The timestamp is the exclusive end of the last observed minute. The entries
are ranked by temporal weight.

| Field | Description |
| --- | --- |
| `dimension` | `physical`, `psychosocial` or `experience` |
| `persona` | A short description of one user characteristic |
| `evidence` | A summary of the observations supporting the description |
| `episodes` | The cited events, with source times, cues, descriptions and window boundaries |
| `weight` | A ranking score based on recurrence and recency, not a probability |

To inspect a run, add `--trace output/trace.json`. In the
[travel planning case](../examples/README.md), follow the March 23
station conversation from the [second week](../examples/week_2.csv)
to the updated profile.

| Trace array | Contents |
| --- | --- |
| `windows` | Two utterances at Campus Station, labeled `OTHER` at 13:18 and `USER` at 13:19 |
| `episodes` | The user’s account of the sprain, with source times and an `explicit` flag |
| `candidates` | The proposed characteristics and their supporting episodes, including any temporary mobility constraint |
| `comparisons` | Decisions about whether new evidence reinforces an existing persona, such as the weekday commute |

The trace is optional and can contain verbatim speech. The final profile
also retains supporting evidence. Keep both files private.

## Context encoding

[Synchronization](../src/sensorpersona/processing/synchronization.py) groups
observations into local one-minute intervals. Numeric values are averaged,
categorical labels use the most frequent value, and a tie goes to the first
observation. Speech remains a time-ordered list. Gaps are left unfilled.

[Compression](../src/sensorpersona/encoding.py) represents each minute by
location, motion, Wi-Fi SSID and the categories of nearby places. MiniLM
embeds distinct descriptions within each window. Adjacent minutes merge
at cosine similarity **≥ 0.3**. Two empty descriptions can also merge.
Each comparison uses the preceding original minute. Merged contexts retain
numeric means, categorical distributions and individual utterances.

Each eight-hour window starts relative to the first observed minute.
The implementation cuts at window boundaries before merging, so a compressed
span cannot cross into the next inference window.

## Evidence and inference

[Episode construction](../src/sensorpersona/reasoning/episodes.py) processes
spatiotemporal and speech observations separately in groups of up to 80
records per request. The caller assigns one-based IDs and recovers timestamps
from the cited input records. The model never supplies authoritative times.

[Persona inference](../src/sensorpersona/reasoning/personas.py) receives
the collected episodes together. A physical pattern requires evidence in
two distinct windows. A preference or constraint may also be supported by
one explicit owner statement. Life experiences require explicit evidence.
Invalid citation IDs fail validation. Candidates with insufficient support
are discarded. See the [prompt guide](../src/sensorpersona/prompts/README.md)
for the four response formats.

The combined episodes must fit the selected model's context window. For long
recordings use chronological batches with `--previous`. Recurrence for a
new candidate is evaluated within each batch, so make each batch long enough
to contain repeated observations. Prior profiles supply established personas
to maintenance, not unpromoted episodes from earlier runs.

## Maintenance

[Clustering](../src/sensorpersona/maintenance/clustering.py) embeds the
dimension, description and evidence of each persona. It rebuilds clusters
from the previous profile before processing the new candidates. An item
joins the nearest centroid only when cosine similarity is **> 0.65**.
Otherwise it starts a new cluster. Each assignment updates the centroid
using the running mean.

[Verification](../src/sensorpersona/maintenance/evidence.py) compares each
candidate with existing members of its cluster. A similar characteristic
keeps the existing description and merges the supporting episodes. Conflicting
and unrelated characteristics retain separate entries. The score at the
batch cutoff is

```text
weight = number of supporting episodes × exp(−days since latest episode / 30)
```

The score can increase when a new observation supports an older trait.
A low score alone never deletes evidence.

## Python example

From the repository root, run both batches in the shell where you completed
[model setup](../README.md#setup). The code reuses the same embedding model
and reads the selected chat model from `MODEL`.

```python
import os
from pathlib import Path

from sensorpersona.pipeline import read_batch, run
from sensorpersona.utils.models import ChatModel, load_encoder

encoder = load_encoder()
ask = ChatModel(os.environ["MODEL"])
profile = None
for filename in ("week_1.csv", "week_2.csv"):
    contexts = read_batch([Path("examples") / filename])
    profile = run(contexts, previous=profile, encoder=encoder, ask=ask)

for item in profile["personas"]:
    print(item["persona"], len(item["episodes"]))
```

To inspect only the synchronized contexts, call `read_batch` without
`run`. For an in-memory session table, use
`sensorpersona.processing.synchronize(table)`.
