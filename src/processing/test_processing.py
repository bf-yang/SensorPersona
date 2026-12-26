"""Offline checks for the sensor adapters. All readings are synthetic."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from sensorpersona.processing import load_session, synchronize
from sensorpersona.pipeline import read_batch
from sensorpersona.processing.location import geocode_locations, lookup_places
from sensorpersona.processing.motion import motion_cues
from sensorpersona.processing.speech import transcribe_segments
from sensorpersona.utils.timestamps import local_times, sample_nearest

ROOT = Path(__file__).resolve().parents[2]


class ProcessingTests(unittest.TestCase):
    def test_session_projects_only_sensor_cues(self):
        cues = load_session(ROOT / "examples/session")
        self.assertEqual(len(cues), 7)
        self.assertNotIn("seconds_elapsed", cues)
        contexts = synchronize(cues)
        self.assertEqual(len(contexts), 2)
        self.assertEqual(contexts.iloc[0].network_ssid, "MetroGuest")
        self.assertEqual(contexts.iloc[0].speech[0]["speaker"], "OTHER")
        self.assertEqual(contexts.iloc[1].speech[0]["speaker"], "USER")

    def test_phone_and_watch_reconstruct_the_week_two_station_visit(self):
        examples = ROOT / "examples"
        phone = load_session(examples / "session")
        watch = pd.read_csv(examples / "watch.csv")
        excerpt = synchronize(pd.concat([phone, watch], ignore_index=True))
        week = read_batch([examples / "week_2.csv"]).loc["2026-03-23 13:17":"2026-03-23 13:19"]
        fields = ["location_name", "network_ssid", "motion_label", "steps"]
        pd.testing.assert_frame_equal(excerpt[fields], week[fields], check_dtype=False)
        for i in [1, 2]:
            for name in ["time", "speaker", "content"]:
                self.assertEqual(excerpt.iloc[i].speech[0][name], week.iloc[i].speech[0][name])

    def test_device_aliases_and_prepared_files(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            clock = "2026-01-05 09:00:00"
            for name, field, value in [
                ("Battery", "batteryLevel", "1"),
                ("Battery_downsample", "batteryLevel", "0.9"),
                ("Pedometer", "steps", "13"),
                ("Brightness", "brightness", "0.5"),
                ("Accelerometer_labeled_downsample", "label", "move"),
            ]:
                (root / f"{name}.csv").write_text(f"time,{field},id\n{clock},{value},unused\n")
            cues = load_session(root)
            self.assertNotIn("id", cues)
            row = synchronize(cues).iloc[0]
            self.assertEqual((row.batteryLevel, row.steps, row.brightness), (0.9, 13, 0.5))
            self.assertEqual(row.motion_label, "move")

    def test_epoch_and_nanosecond_precision(self):
        t = pd.Series(["1767574800123456789"])
        utc = local_times(t, "UTC").iloc[0]
        self.assertEqual(utc.value, int(t[0]))
        self.assertEqual(local_times(t, "Asia/Hong_Kong").iloc[0] - utc, pd.Timedelta(hours=8))
        with self.assertRaises(ValueError):
            local_times(pd.Series(["1767574800"]), "UTC")

    def test_nearest_tick_ties_and_gaps(self):
        rng = np.random.default_rng(7)
        for start_at_first in (False, True):
            for times in ([0, 9, 11, 63, 63, 100], sorted(rng.integers(3, 500, 75))):
                frame = pd.DataFrame({"seconds_elapsed": times})
                ticks = range(times[0] if start_at_first else 0, times[-1] + 1, 10)
                original = sorted({(frame.seconds_elapsed - t).abs().idxmin() for t in ticks})
                result = sample_nearest(frame, 10, from_first=start_at_first)
                self.assertEqual(result.index.tolist(), original)

    def test_geocoding_requires_consent_and_drops_coordinates(self):
        def lookup(lat, lon):
            def fake(endpoint, **kwargs):
                if "reverse" in endpoint:
                    return {"formatted": "Park"}
                self.assertEqual(kwargs["filter"], "circle:2.0,1.0,200")
                return {"name": "Cafe", "distance": 22} if kwargs["categories"] == "catering.restaurant" else {}
            return lookup_places(lat, lon, request=fake)

        with TemporaryDirectory() as tmp:
            (Path(tmp) / "Location.csv").write_text("time,latitude,longitude\n2026-01-01,1,2\n")
            with self.assertRaisesRegex(ValueError, "geocode"):
                load_session(tmp)
        frame = pd.DataFrame({"time": pd.to_datetime(["2026-01-01"]), "latitude": [1], "longitude": [2]})
        row = geocode_locations(frame, lookup).iloc[0]
        self.assertEqual(row.location_name, "Park")
        self.assertEqual(row.restaurant, "Cafe (22.0m)")
        self.assertNotIn("latitude", row)

    def test_motion_windows_cross_chunk_boundaries(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "Accelerometer.csv"
            times = pd.date_range("2026-01-01", periods=87, freq="50ms")
            pd.DataFrame({"time": times, "x": np.arange(87), "y": 0, "z": 1}).to_csv(path, index=False)

            def classify(batch):
                self.assertEqual(batch.shape[1:], (3, 40))
                return np.column_stack([20 - batch[:, 0, 0], batch[:, 0, 0]])

            frame = motion_cues(path, classify, "UTC", chunk_size=17)
            self.assertEqual(frame.motion_label.tolist(), ["still", "move"])
            self.assertEqual(frame.time.tolist(), [times[0], times[40]])

    def test_speech_offsets_and_attribution(self):
        class Recognizer:
            def generate(self, **kwargs):
                return [{"text": "<|en|><|NEUTRAL|><|Speech|><|itn|>Hello!"}]

        start = pd.Timestamp("2026-01-05 08:50:00")
        rows = list(transcribe_segments(["first.wav", "second.wav"], start, Recognizer()))
        self.assertEqual(rows[1]["time"], start + pd.Timedelta(seconds=30))
        self.assertEqual(rows[0]["content"], "Hello!")
        self.assertNotIn("speaker", rows[0])
