"""Progress accounting, timing and demonstration invariance regression tests."""
from contextlib import redirect_stdout
import io
import unittest
from unittest.mock import patch

import numpy as np

from autonomous_driving.generate_dataset import collect
from autonomous_driving.progress import DatasetProgress, duration


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class DatasetProgressTests(unittest.TestCase):
    def test_durations(self):
        self.assertEqual(duration(None), "estimating...")
        self.assertEqual(duration(0), "00:00:00")
        self.assertEqual(duration(3661), "01:01:01")

    def test_episode_eta_and_total_across_splits(self):
        clock = Clock()
        stream = io.StringIO()
        with redirect_stdout(stream):
            progress = DatasetProgress(4, log_every=25, clock=clock)
            progress.start_split("train", 2)
            self.assertIn("total ETA estimating...", stream.getvalue())
            clock.now = 4
            progress.step()
            progress.episode_done()
            self.assertIn("split ETA 00:00:04 | total ETA 00:00:12", stream.getvalue())
            clock.now = 8
            progress.step()
            progress.episode_done()
            self.assertIn("split ETA 00:00:00 | total ETA 00:00:08", stream.getvalue())
            progress.start_split("val", 1)
            self.assertIn("[val] episodes 0/1", stream.getvalue())
            clock.now = 12
            progress.step()
            progress.episode_done()
            progress.start_split("test", 1)
            clock.now = 16
            progress.step()
            progress.episode_done()
        last = stream.getvalue().splitlines()[-1]
        self.assertIn("[test] episodes 1/1 (100.0%)", last)
        self.assertIn("overall 4/4 (100.0%)", last)
        self.assertIn("elapsed 00:00:16", last)
        self.assertIn("total ETA 00:00:00", last)

    def test_time_trigger_reports_inside_an_episode(self):
        clock = Clock()
        stream = io.StringIO()
        with redirect_stdout(stream):
            progress = DatasetProgress(100, log_seconds=10, clock=clock)
            progress.start_split("train", 100)
            clock.now = 9
            progress.step()
            self.assertEqual(len(stream.getvalue().splitlines()), 1)
            clock.now = 10
            progress.step()
        self.assertEqual(len(stream.getvalue().splitlines()), 2)
        self.assertIn("decisions 2 | elapsed 00:00:10", stream.getvalue())
        self.assertIn("total ETA estimating...", stream.getvalue())

    def test_episode_trigger_is_independent_of_time(self):
        clock = Clock()
        stream = io.StringIO()
        with redirect_stdout(stream):
            progress = DatasetProgress(5, log_every=2, log_seconds=100, clock=clock)
            progress.start_split("train", 5)
            for _ in range(5):
                clock.now += 1
                progress.step()
                progress.episode_done()
        self.assertEqual(len(stream.getvalue().splitlines()), 5)  # initial, 1, 2, 4, final
        self.assertIn("episodes 4/5", stream.getvalue())

    def test_invalid_intervals(self):
        for every, seconds in [(0, 10), (-1, 10), (1, 0), (1, -1), (1, float("nan")), (1, float("inf"))]:
            with self.subTest(every=every, seconds=seconds):
                with self.assertRaises(ValueError):
                    DatasetProgress(10, every, seconds)

    def test_logging_does_not_change_demonstrations(self):
        class Env:
            def reset(self, seed):
                self.seed = seed
                self.steps = 0
                return np.full((5, 5), seed, dtype=np.float32), {}

            def step(self, action):
                self.steps += 1
                return np.full((5, 5), self.seed + self.steps, dtype=np.float32), 0, self.steps == 2, False, {}

        def decision(teacher, observation):
            q = np.arange(5, dtype=np.float32) + observation[0, 0]
            return int(q.argmax()), q

        with patch("autonomous_driving.generate_dataset.teacher_decision", side_effect=decision):
            plain = collect(Env(), None, 1000, 3)
            with redirect_stdout(io.StringIO()):
                progress = DatasetProgress(3)
                progress.start_split("train", 3)
                logged = collect(Env(), None, 1000, 3, progress=progress)
        for key in plain:
            np.testing.assert_array_equal(plain[key], logged[key])
        self.assertEqual(progress.completed, 3)
        self.assertEqual(progress.decisions, 6)


if __name__ == "__main__":
    unittest.main()
