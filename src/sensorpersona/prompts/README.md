# SensorPersona prompts

These four Markdown files are the system messages used at runtime. Each
request pairs one of them with a JSON user message. The
[model adapter](../utils/models.py) reads the templates from the installed
package, so a run does not depend on the working directory.

| Prompt | Model input | Output used by SensorPersona |
| --- | --- | --- |
| [Spatiotemporal episodes](spatiotemporal.md) | Compressed location, motion, network and device contexts | Stays, movements and device activity with supporting record IDs |
| [Social interactions](speech.md) | Timestamped transcripts and available speaker labels | Attributed statements and whether a claim is explicit |
| [Persona inference](persona.md) | Episodes from all observed windows in this batch | One characteristic and its supporting episode IDs per candidate |
| [Pairwise verification](relation.md) | A stored persona and a candidate in the same cluster | A decision to merge their evidence or keep them separate |

## Trace the travel planning case

In the [second week](../../../examples/week_2.csv), two people at Campus
Station make different choices about the stairs. Their utterances occur a
minute apart. The distinction matters when an agent plans a route.

1. **Reconstruct the commute.** The [episode builder](../reasoning/episodes.py)
   sends the station observations and train Wi-Fi readings to the
   spatiotemporal prompt. The resulting episodes can support a rail commute.
2. **Attribute the speech.** At 13:18 on March 23, `OTHER` mentions taking
   the stairs. At 13:19, `USER` reports a sprain and chooses the elevator.
   Only the second statement can establish the user’s injury. Record IDs
   are local to each request and resolve to the original timestamps.
3. **Combine evidence across episodes.** [Persona inference](../reasoning/personas.py)
   assigns a new set of IDs to the episodes. Repeated trips can support a
   routine. The March 26 statement about stairs adds evidence for a current
   mobility constraint without implying a lifelong preference.
4. **Update the profile.** [Verification](../maintenance/evidence.py) can
   merge matching commute patterns from [week one](../../../examples/week_1.csv)
   and week two. The new mobility constraint remains a separate characteristic.

## Inspect or adapt a prompt

Run the example with `--trace output/trace.json` and compare the
`windows`, `episodes`, `candidates` and `comparisons` arrays. Prompt examples
illustrate the JSON format. Their contents are never appended to the sensor
records. The model can still make attribution errors, so inspect the sources.

Use an editable installation when changing these files. Restart a running
Python process to reload cached templates. Preserve the response fields,
ID scopes and allowed labels expected by the corresponding caller.
