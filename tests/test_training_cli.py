"""End-to-end training/checkpoint checks on a tiny synthetic dataset."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from autonomous_driving.model import build_student, load_student
from autonomous_driving.train_student import main


class TrainingCLITests(unittest.TestCase):
    def test_pgd_finetuning_saves_separate_compatible_checkpoint_and_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            rng = np.random.default_rng(0)
            for i, split in enumerate(("train", "val", "test")):
                x = rng.uniform(-0.5, 0.5, (12, 5, 5)).astype(np.float32)
                x[:, :, 0] = 1
                x[:, 3, :] = 0  # A padded neighbour slot.
                np.savez(data / f"{split}.npz", x=x.reshape(-1, 25),
                         y=np.arange(12, dtype=np.int64) % 5, q=rng.normal(size=(12, 5)).astype(np.float32),
                         episode_seed=np.full(12, i, dtype=np.int64))
            baseline = root / "checkpoints" / "student" / "best.pt"
            baseline.parent.mkdir(parents=True)
            torch.manual_seed(0)
            torch.save(dict(hidden_sizes=[8], state_dict=build_student([8]).state_dict()), baseline)
            original = baseline.read_bytes()
            argv = ["train_student", "--pgd", "--data", str(data), "--epochs", "2", "--batch-size", "4",
                    "--hidden-sizes", "8", "--device", "cpu", "--pgd-steps", "2", "--pgd-eval-steps", "3",
                    "--init-from", str(baseline), "--kd-weight", "0.2"]
            output = io.StringIO()
            with patch("sys.argv", argv), patch("autonomous_driving.train_student.ROOT", root), redirect_stdout(output):
                main()
            pgd_dir = root / "checkpoints" / "student_pgd"
            checkpoint = torch.load(pgd_dir / "best.pt", weights_only=True)
            config = json.loads((pgd_dir / "training_config.json").read_text())
            metrics = json.loads((pgd_dir / "training_metrics.json").read_text())
            self.assertEqual(baseline.read_bytes(), original)
            self.assertEqual(checkpoint["hidden_sizes"], [8])
            self.assertIn("val_pgd_accuracy", checkpoint)
            self.assertEqual(config["resolved_device"], "cpu")
            self.assertEqual(config["pgd_epsilon"], [0.01] * 4)
            self.assertEqual(len(metrics["history"]), 2)
            self.assertLessEqual(metrics["test"]["pgd_accuracy"], metrics["test"]["clean_accuracy"])
            self.assertIn("val clean", output.getvalue())
            self.assertIn("Held-out teacher imitation", output.getvalue())
            scores = load_student(pgd_dir / "best.pt")(torch.zeros(2, 25))
            self.assertEqual(tuple(scores.shape), (2, 5))

    def test_pgd_rejects_the_clean_output_directory_before_writing(self):
        argv = ["train_student", "--pgd", "--output", "checkpoints/student", "--device", "cpu"]
        stderr = io.StringIO()
        with patch("sys.argv", argv), redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
            main()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("preserve the clean/source checkpoint", stderr.getvalue())

    def test_explicit_cuda_failure_happens_before_dataset_loading(self):
        argv = ["train_student", "--device", "cuda", "--data", "missing-data"]
        stderr = io.StringIO()
        with patch("sys.argv", argv), patch("torch.cuda.is_available", return_value=False), \
                redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
            main()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("CUDA requested but unavailable", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
