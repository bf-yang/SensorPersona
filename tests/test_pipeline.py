"""Exercise the public API and provenance rules without a network or model download."""

import json
import unittest
from copy import deepcopy
from datetime import datetime, timedelta
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from sensorpersona.encoding import encode_windows
from sensorpersona.maintenance import compute_weight, maintain
from sensorpersona.pipeline import read_batch, run
from sensorpersona.processing import synchronize
from sensorpersona.reasoning import cited_records, construct_episodes
from sensorpersona.reasoning.personas import supported
from sensorpersona.utils.io import write_json
from sensorpersona.utils.models import load_system_prompt

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class Encoder:
    """Keep physical and psychosocial descriptions in separate test clusters."""

    def encode(self, texts, **options):
        return np.array([[0.0, 1.0] if "psychosocial" in t else [1.0, 0.0] for t in texts])


def replay(prompt, data):
    """Small deterministic model responses for the two library recordings."""
    if prompt == load_system_prompt("relation"):
        return {"relationship": "similar"}
    if "records" in data:
        return {"episodes": [{
            "description": "Library visit" if "start" in data["records"][0] else "Desk preference",
            "cues": "Observed", "explicit": True, "source_ids": [1],
        }]}
    return {"personas": [
        {"dimension": "physical", "persona": "Visits the library.",
         "evidence": "Two visits.", "episode_ids": [1, 3]},
        {"dimension": "psychosocial", "persona": "Likes quiet desks.",
         "evidence": "Stated by the user.", "episode_ids": [2]},
    ]}


class PipelineTests(unittest.TestCase):
    def test_update_preserves_original_state_and_trace(self):
        first = run(read_batch([EXAMPLES / "library.csv"]), encoder=Encoder(), ask=replay)
        original = deepcopy(first)
        trace = {}
        newer = read_batch([EXAMPLES / "next_week.csv"])
        updated = run(newer, previous=first, encoder=Encoder(), ask=replay, trace=trace)
        self.assertEqual(first, original)
        self.assertEqual([len(p["episodes"]) for p in updated["personas"]], [4, 2])
        self.assertEqual([len(p["episodes"]) for p in trace["candidates"]], [2, 1])
        self.assertEqual(len(trace["comparisons"]), 2)
        self.assertEqual(len(trace["windows"]), 2)
        self.assertEqual(updated["as_of"], "2026-01-13 09:01:00")
        with self.assertRaisesRegex(ValueError, "overlap"):
            run(newer, previous=updated)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.json"
            write_json(path, trace)
            self.assertEqual(json.loads(path.read_text()), trace)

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
