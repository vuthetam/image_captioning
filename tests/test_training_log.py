"""Epoch logs persist incrementally and only the main process writes."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.shared.training_log import TrainingLog


class TrainingLogTests(unittest.TestCase):
    def test_records_are_saved_after_each_epoch_before_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run" / "training_log.json"
            with patch("src.shared.training_log.subprocess.run", side_effect=FileNotFoundError):
                logger = TrainingLog(path, {"seed": 42, "model_config": {"pipeline": "test"}})
            initial = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(initial["status"], "running")
            self.assertEqual(initial["epochs"], [])
            self.assertEqual(initial["total_epoch_seconds"], 0)
            self.assertIsNone(initial["git_commit"])
            logger.record_epoch(1, 2.1, 1e-4, 10.5)
            first = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(first["status"], "running")
            self.assertEqual(first["total_epoch_seconds"], 10.5)
            self.assertEqual(first["epochs"], [dict(epoch=1, train_loss=2.1, learning_rate=1e-4, duration_seconds=10.5)])
            logger.record_epoch(2, 1.9, 5e-5, 9.5, alpha=.31)
            second = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(second["epochs"][0], first["epochs"][0])
            self.assertEqual(second["epochs"][1]["alpha"], .31)
            self.assertEqual(second["total_epoch_seconds"], 20.)
            logger.finish()
            final = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(final["status"], "completed")
            self.assertEqual(final["seed"], 42)
            self.assertIn("finished_at", final)
            self.assertEqual(len(final["epochs"]), 2)
            self.assertEqual(final["total_epoch_seconds"], 20.)

    def test_non_main_process_does_not_write_or_run_git(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "worker" / "training_log.json"
            with patch("src.shared.training_log.subprocess.run") as git:
                logger = TrainingLog(path, {"seed": 42}, enabled=False)
                logger.record_epoch(1, 2., 1e-4, 1.)
                logger.finish()
            git.assert_not_called()
            self.assertFalse(path.parent.exists())


if __name__ == "__main__":
    unittest.main()
