# Planning a five-day Easter trip

> I could use a change of scenery. Can you plan a five-day trip out of town for the Easter holiday?

The request leaves several decisions open. How early should the first activity
start? Is a rail transfer with a long staircase a good fit? Where would the
traveler enjoy spending a free afternoon?

This example adapts the mobility and dining observations in **Figure 5** and
the travel request in **Figure 6** of the SensorPersona paper. The two weeks
form one fictional timeline. All timestamps, place names, Wi-Fi identifiers,
step counts, and utterances are synthetic. The request is paraphrased.

## Run the case

Complete [setup](../README.md#setup) and run these commands from the repository
root in the same shell. The first two calls build and update a profile. The
third makes one additional request to the configured chat model.

```bash
python -m sensorpersona examples/week_1.csv --model "$MODEL" \
  --trace output/week_1_trace.json -o output/personas.json

python -m sensorpersona examples/week_2.csv --model "$MODEL" \
  --previous output/personas.json --trace output/trace.json -o output/updated.json

python examples/plan_trip.py output/updated.json --model "$MODEL"
```

## Follow the evidence

**Week 1 · A recurring schedule.** On March 16 and 19, the phone moves
from Riverside Station to Campus Station, with an onboard Wi-Fi connection
in between. On both days, the phone connects to the lab network around
13:30 and is still observed there shortly before 22:00. These [observations](week_1.csv)
support afternoon and evening lab visits. They do not establish a wake-up
time or continuous presence between samples.

**Week 2 · A change in mobility.** On March 23, another speaker says
“I always take the stairs.” The user reports a recent ankle sprain and
chooses the elevator. On March 26, the user again mentions difficulty with
stairs. In the [second batch](week_2.csv), the repeated commute can reinforce
an existing routine while the user’s statements introduce a temporary
constraint. The step counts alone cannot establish an injury.

**Across weekends · Exploring food.** Location and Wi-Fi place the user at
different markets and restaurants. The accompanying conversations about
trying unfamiliar dishes help distinguish an interest in exploring local
food from simply passing a restaurant.

Open `output/updated.json` and inspect each persona’s `episodes`. Follow the
March 23 conversation through `windows`, `episodes`, and `candidates` in
`output/trace.json`. The [prompt guide](../src/sensorpersona/prompts/README.md)
explains how the speaker labels and source times are preserved.

## From profile to itinerary

In Figure 6, the agent suggests a relaxed trip through Japan’s Kansai region.
The itinerary uses Osaka as a base for three nights, includes one night in
Kyoto, and favors rail connections, short walks, and time for local food.

The [planner](plan_trip.py) receives the same request on every run. Its only
personal context is a numbered list of inferred descriptions. The destination
and itinerary from the paper are never supplied to the model. Each day’s
citations resolve to the corresponding descriptions and episode counts in
the local profile.

To see which constraints were already available after the first week, run
`python examples/plan_trip.py output/personas.json --model "$MODEL"`.
Check the cited evidence for each decision. Destinations and wording can
vary across runs.

## Inspect the sensor inputs locally

The [phone logs](session) and [watch export](watch.csv) cover the same
March 23 station visit already present in `week_2.csv`. Follow the
[alignment example](../docs/processing.md#aligning-phone-and-wearable-exports)
to inspect this excerpt without calling a model. Keep it separate from the
two weekly inputs to avoid duplicate observations.
