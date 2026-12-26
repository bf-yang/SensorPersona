"""Exercise the public API and provenance rules without a network or model download."""

import json
import unittest
from copy import deepcopy
from datetime import datetime, timedelta
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from examples.plan_trip import plan_trip
from sensorpersona.encoding import encode_windows
from sensorpersona.maintenance import compute_weight, maintain
from sensorpersona.pipeline import read_batch, run
from sensorpersona.processing import synchronize
from sensorpersona.reasoning import cited_records, construct_episodes
from sensorpersona.reasoning.personas import supported
from sensorpersona.utils.io import write_json
from sensorpersona.utils.models import load_system_prompt

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


class Encoder:
    """Keep each persona dimension in a separate test cluster."""

    def encode(self, texts, **options):
        vectors = {"type: psychosocial": [0, 1, 0], "type: experience": [0, 0, 1]}
        return np.array([vectors.get(t.splitlines()[0], [1, 0, 0]) for t in texts], dtype=float)


def replay(prompt, data):
    """Replay a subset of the travel case to test citations without an LLM."""
    if prompt == load_system_prompt("relation"):
        return {"relationship": "similar"}
    if prompt == load_system_prompt("speech"):
        # Deliberately flag both speakers. The caller must check attribution.
        return {"episodes": [
            {"description": r["content"], "cues": r["content"],
             "explicit": True, "source_ids": [r["id"]]}
            for r in data["records"]
        ]}
    if prompt == load_system_prompt("spatiotemporal"):
        return {"episodes": [
            {"description": "Train ride", "cues": r["network_ssid"], "source_ids": [r["id"]]}
            for r in data["records"] if r.get("network_ssid") == "CityRail-Onboard"
        ]}
    candidates = []
    for dimension, description, cue in [
        ("physical", "Regularly travels by rail.", "CityRail-Onboard"),
        ("experience", "Recently sprained an ankle.", "sprained"),
        ("psychosocial", "Currently needs elevators.", "elevator"),
    ]:
        ids = [e["id"] for e in data["episodes"] if cue in e["cues"]]
        if ids:
            candidates.append({"dimension": dimension, "persona": description,
                               "evidence": cue, "episode_ids": ids})
    return {"personas": candidates}


class PipelineTests(unittest.TestCase):
    def test_update_preserves_original_state_and_trace(self):
        first = run(read_batch([EXAMPLES / "week_1.csv"]), encoder=Encoder(), ask=replay)
        original = deepcopy(first)
        trace = {}
        newer = read_batch([EXAMPLES / "week_2.csv"])
        updated = run(newer, previous=first, encoder=Encoder(), ask=replay, trace=trace)
        self.assertEqual(first, original)
        self.assertEqual([len(p["episodes"]) for p in first["personas"]], [2])
        support = {p["dimension"]: p["episodes"] for p in updated["personas"]}
        self.assertEqual([e["start"][:10] for e in support["physical"]],
                         ["2026-03-16", "2026-03-19", "2026-03-23", "2026-03-26"])
        self.assertEqual([e["start"] for e in support["experience"]], ["2026-03-23 13:19:00"])
        self.assertEqual(len(support["psychosocial"]), 2)
        other = next(e for e in trace["episodes"] if e["start"] == "2026-03-23 13:18:00")
        self.assertFalse(other["explicit"])
        self.assertEqual(len(trace["comparisons"]), 1)
        self.assertEqual(len(trace["windows"]), 6)
        self.assertEqual(updated["as_of"], "2026-03-29 14:29:00")
        with self.assertRaisesRegex(ValueError, "overlap"):
            run(newer, previous=updated)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.json"
            write_json(path, trace)
            self.assertEqual(json.loads(path.read_text()), trace)

    def test_planner_receives_only_descriptions_and_resolves_citations(self):
        profile = {"personas": [{"persona": "Travels by rail.", "episodes": [{"cues": "private"}]}]}
        days = [{"plan": "Take a local train.", "persona_ids": [1]}] * 5

        def planner(prompt, data):
            self.assertEqual(set(data), {"request", "personas"})
            self.assertEqual(data["personas"], [{"id": 1, "description": "Travels by rail."}])
            return {"destination": "Example city", "days": days}

        result = plan_trip(profile, planner)
        self.assertIn("Day 5", result)
        self.assertIn("Travels by rail. (1 supporting episode)", result)
        self.assertNotIn("private", result)
        days[0] = {"plan": "Uncited claim", "persona_ids": [2]}
        with self.assertRaisesRegex(ValueError, "Invalid persona_ids"):
            plan_trip(profile, planner)

    def test_window_boundary_and_observation_gaps(self):
        data = StringIO("time,location_name\n2026-01-01 00:00,A\n2026-01-01 07:59,A\n"
                        "2026-01-01 08:00,A\n2026-01-01 08:01,A\n")
        windows = list(encode_windows(synchronize(data), Encoder()))
        self.assertEqual([len(rows) for _, rows in windows], [2, 1])
        self.assertEqual(windows[1][1][0]["end"], "2026-01-01 08:02:00")

    def test_unattributed_speech_cannot_establish_an_experience(self):
        record = {"time": "2026-01-01 00:00:00", "content": "I moved recently."}
        for speaker in ("OTHER", "", "USER"):
            episodes = list(construct_episodes("a", "speech", [dict(record, speaker=speaker)], replay, ""))
            self.assertEqual(supported("experience", episodes), speaker == "USER")
            self.assertFalse(supported("physical", episodes + episodes))

    def test_bad_ids_cannot_become_evidence(self):
        for ids in ([], [False], [-1], [0], [3], [1.5], "1"):
            with self.assertRaises(ValueError):
                cited_records({"source_ids": ids}, "source_ids", ["a", "b"])

    def test_conflicts_and_temporal_decay(self):
        now = datetime.fromisoformat("2026-01-01 12:00:00")
        item = {"persona": "Walks to work", "dimension": "physical", "evidence": "walk",
                "episodes": [{"end": str(now)}]}
        other = dict(item, persona="Never walks to work")
        result = maintain([item], [other], Encoder(), lambda *_: {"relationship": "conflict"}, now)
        self.assertEqual(len(result), 2)
        self.assertAlmostEqual(compute_weight(item, now + timedelta(days=30)), np.exp(-1))
