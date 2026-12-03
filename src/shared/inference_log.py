"""Time distributed generation and save its explicitly scoped measurements."""

import json
from pathlib import Path
from time import perf_counter

import torch


class InferenceTimer:
    def __init__(self, accelerator):
        self.accelerator = accelerator

    def start(self):
        if self.accelerator.device.type == "cuda":
            torch.cuda.synchronize(self.accelerator.device)
        self.accelerator.wait_for_everyone()
        self.started = perf_counter()

    def stop(self):
        if self.accelerator.device.type == "cuda":
            torch.cuda.synchronize(self.accelerator.device)
        elapsed = perf_counter() - self.started
        elapsed_tensor = torch.tensor([elapsed], dtype=torch.float64, device=self.accelerator.device)
        # The slowest process determines the generation time for the whole job.
        elapsed_by_process = self.accelerator.gather(elapsed_tensor)
        return elapsed_by_process.max().item()


def save_inference_log(path, metadata, total_generation_seconds, num_images):
    data = dict(
        metadata, num_images=int(num_images), total_generation_seconds=float(total_generation_seconds),
        seconds_per_image=float(total_generation_seconds) / num_images if num_images else None,
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
