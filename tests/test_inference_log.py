"""Generation timing excludes setup and uses the slowest distributed process."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from src.shared.inference_log import InferenceTimer, save_inference_log


class InferenceLogTests(unittest.TestCase):
    def test_cpu_timer_synchronizes_start_and_uses_slowest_process(self):
        accelerator = SimpleNamespace(device=torch.device("cpu"), wait_for_everyone=Mock(),
                                      gather=Mock(return_value=torch.tensor([1.25, 2.5], dtype=torch.float64)))
        timer = InferenceTimer(accelerator)
        with patch("src.shared.inference_log.perf_counter", side_effect=[10., 11.25]) as clock:
            with patch("src.shared.inference_log.torch.cuda.synchronize") as synchronize:
                timer.start()
                accelerator.wait_for_everyone.assert_called_once()
                self.assertEqual(clock.call_count, 1)
                elapsed = timer.stop()
        synchronize.assert_not_called()
        torch.testing.assert_close(accelerator.gather.call_args.args[0], torch.tensor([1.25], dtype=torch.float64))
        self.assertEqual(elapsed, 2.5)

    def test_cuda_timer_waits_for_gpu_on_both_boundaries(self):
        local_elapsed = torch.tensor([1.25], dtype=torch.float64)
        accelerator = SimpleNamespace(device=torch.device("cuda:0"), wait_for_everyone=Mock(),
                                      gather=Mock(return_value=local_elapsed))
        timer = InferenceTimer(accelerator)
        with patch("src.shared.inference_log.perf_counter", side_effect=[10., 11.25]):
            with patch("src.shared.inference_log.torch.cuda.synchronize") as synchronize:
                with patch("src.shared.inference_log.torch.tensor", return_value=local_elapsed):
                    timer.start()
                    self.assertEqual(timer.stop(), 1.25)
        self.assertEqual(synchronize.call_count, 2)
        for call in synchronize.call_args_list:
            self.assertEqual(call.args, (accelerator.device,))

    def test_log_preserves_scope_and_reports_batch_average(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "inference_log.json"
            metadata = dict(pipeline="test", cache_policy="lazy_cpu_per_process_initially_empty")
            save_inference_log(path, metadata, 3.5, 7)
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["num_images"], 7)
            self.assertEqual(data["total_generation_seconds"], 3.5)
            self.assertEqual(data["seconds_per_image"], .5)
            self.assertEqual(data["cache_policy"], metadata["cache_policy"])
            save_inference_log(path, metadata, 0., 0)
            self.assertIsNone(json.loads(path.read_text(encoding="utf-8"))["seconds_per_image"])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_real_cuda_timer_smoke(self):
        accelerator = SimpleNamespace(device=torch.device("cuda:0"), wait_for_everyone=Mock(), gather=lambda value: value)
        values = torch.ones(4, 4, device=accelerator.device)
        timer = InferenceTimer(accelerator)
        timer.start()
        torch.mm(values, values)
        self.assertGreater(timer.stop(), 0.)


if __name__ == "__main__":
    unittest.main()
