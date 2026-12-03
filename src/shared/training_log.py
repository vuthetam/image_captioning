"""Structured epoch logs; console capture remains the launch command's job."""

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


class TrainingLog:
    def __init__(self, path, metadata, enabled=True):
        self.path = Path(path)
        self.enabled = enabled
        self.data = dict(metadata, started_at=datetime.now(timezone.utc).isoformat(), status="running", epochs=[])
        if self.enabled:
            try:
                result = subprocess.run(
                    ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2],
                    capture_output=True, text=True, check=True, timeout=5,
                )
                self.data["git_commit"] = result.stdout.strip()
            except (OSError, subprocess.SubprocessError):
                self.data["git_commit"] = None
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._save()

    def record_epoch(self, epoch, train_loss, learning_rate, duration_seconds, **metrics):
        if not self.enabled:
            return
        self.data["epochs"].append(dict(
            epoch=int(epoch), train_loss=float(train_loss), learning_rate=float(learning_rate),
            duration_seconds=float(duration_seconds), **metrics,
        ))
        self._save()

    def finish(self):
        if not self.enabled:
            return
        self.data["status"] = "completed"
        self.data["finished_at"] = datetime.now(timezone.utc).isoformat()
        self._save()

    def _save(self):
        self.data["total_epoch_seconds"] = sum(epoch["duration_seconds"] for epoch in self.data["epochs"])
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
