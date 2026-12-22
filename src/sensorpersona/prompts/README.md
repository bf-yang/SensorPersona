# SensorPersona prompts

These four Markdown files are the system messages used at runtime. Each
request pairs one of them with a JSON user message. The
[model adapter](../utils/models.py) reads the templates from the installed
package, so a run does not depend on the working directory.

| Prompt | What the model sees | What the caller keeps |
| --- | --- | --- |
| [Spatiotemporal episodes](spatiotemporal.md) | Compressed location, motion, network and device contexts | Stays, movements and device activity with supporting record IDs |
| [Social interactions](speech.md) | Timestamped transcripts and available speaker labels | Attributed statements and whether a claim is explicit |
| [Persona inference](persona.md) | Episodes from all observed windows in this batch | One characteristic and its supporting episode IDs per candidate |
| [Pairwise verification](relation.md) | A stored persona and a candidate in the same cluster | A decision to merge their evidence or keep them separate |

## Follow an observation through the prompts

Consider the [library example](../../../examples/library.csv). On the first
morning the user says “I prefer a quiet desk near a window.” The phone also
records a visit to the library on the next morning.

1. The [episode builder](../reasoning/episodes.py) sends place observations and
   speech in separate requests. Both requests can use record ID 1. The ID is
   meaningful only in its own request.
2. The caller resolves each ID to an observed time. It assigns a new set of
   IDs to the collected episodes before [persona inference](../reasoning/personas.py).
3. The two visits can support a recurring physical pattern. The seating
   preference needs only the directly attributed statement. The visits
   alone say nothing about where the user prefers to sit.
4. When the same preference appears [a week later](../../../examples/next_week.csv),
   [verification](../maintenance/evidence.py) can combine its evidence with
   the existing profile. A contradiction stays separate.

## Inspect or adapt a prompt

Run the example with `--trace output/trace.json` and compare the
`windows`, `episodes`, `candidates` and `comparisons` arrays. Prompt examples
illustrate the JSON format. Their contents are never appended to the sensor
records. The model can still make attribution errors, so inspect the sources.

Use an editable installation when changing these files. Restart a running
Python process to reload cached templates. Preserve the response fields,
ID scopes and allowed labels expected by the corresponding caller.
