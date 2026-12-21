"""Regression checks for episode-separated dataset generation.

Run with: python -m unittest discover -s tests -v
"""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from autonomous_driving.generate_dataset import main, make_splits


class DatasetSplitTests(unittest.TestCase):
    def test_default_seed_starts_are_preserved(self):
        self.assertEqual(make_splits(1000, 150, 100), [
            ("train", 1000, 1000), ("val", 10000, 150), ("test", 100000, 100),
        ])

    def test_requested_ten_thousand_episode_dataset(self):
        self.assertEqual(make_splits(10000, 200, 1000), [
            ("train", 1000, 10000), ("val", 11000, 200), ("test", 100000, 1000),
        ])

    def test_ranges_never_overlap_including_old_boundaries(self):
        for counts in [(1, 1, 1), (8999, 200, 1000), (9000, 200, 1000),
                       (9001, 200, 1000), (10000, 90000, 1000), (100000, 200, 1000)]:
            with self.subTest(counts=counts):
                splits = make_splits(*counts)
                self.assertEqual([count for _, _, count in splits], list(counts))
                for left, right in zip(splits, splits[1:]):
                    self.assertLess(left[1] + left[2] - 1, right[1])

    def test_test_start_moves_when_needed(self):
        self.assertEqual(make_splits(100000, 200, 1000), [
            ("train", 1000, 100000), ("val", 101000, 200), ("test", 101200, 1000),
        ])

    def test_zero_and_negative_episode_counts_are_rejected(self):
        for index, name in enumerate(["train", "val", "test"]):
            for invalid in [0, -1]:
                counts = [10000, 200, 1000]
                counts[index] = invalid
                with self.subTest(counts=counts):
                    with self.assertRaisesRegex(ValueError, f"--{name}-episodes must be positive"):
                        make_splits(*counts)

    def test_dry_run_accepts_requested_command_without_collecting(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "not-created"
            argv = ["generate_dataset", "--train-episodes", "10000", "--val-episodes", "200",
                    "--test-episodes", "1000", "--dry-run", "--output", str(output)]
            stdout = io.StringIO()
            with patch("sys.argv", argv), redirect_stdout(stdout), \
                    patch("autonomous_driving.generate_dataset.load_teacher") as teacher, \
                    patch("autonomous_driving.generate_dataset.make_env") as env:
                main()
            teacher.assert_not_called()
            env.assert_not_called()
            self.assertFalse(output.exists())
            self.assertIn("train: 10000 episodes, seeds 1000..10999", stdout.getvalue())
            self.assertIn("val: 200 episodes, seeds 11000..11199", stdout.getvalue())
            self.assertIn("test: 1000 episodes, seeds 100000..100999", stdout.getvalue())
            self.assertIn("--episodes 1000 --seed-start 100000", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
