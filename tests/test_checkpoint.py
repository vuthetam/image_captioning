"""Checkpoint metadata access must preserve existing loading and return values."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from src.shared.checkpoint import load_checkpoint, save_checkpoint, save_epoch_checkpoint
from src.shared.vocabulary import Vocabulary


class CheckpointMetadataTests(unittest.TestCase):
    def test_legacy_checkpoint_keeps_three_values_and_excludes_optimizer_state_from_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.pth"
            model = torch.nn.Linear(2, 1)
            optimizer = torch.optim.AdamW(model.parameters())
            save_checkpoint(path, model, optimizer, epoch=3, train_loss=1.2, best_val_loss=1.1)
            restored = torch.nn.Linear(2, 1)

            self.assertEqual(load_checkpoint(path, restored), (3, 1.2, 1.1))
            epoch, train_loss, val_loss, metadata = load_checkpoint(path, restored, return_metadata=True)
            self.assertEqual((epoch, train_loss, val_loss), (3, 1.2, 1.1))
            self.assertEqual(metadata, {"epoch": 3, "train_loss": 1.2, "best_val_loss": 1.1})
            for name, parameter in model.state_dict().items():
                torch.testing.assert_close(restored.state_dict()[name], parameter, rtol=0, atol=0)

    def test_epoch_checkpoint_exposes_configuration_without_changing_saved_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "epoch_01.pth"
            model = torch.nn.Linear(2, 1)
            config = {"fusion_context_type": "captions", "top_k": 4}
            vocab = Vocabulary()
            accelerator = SimpleNamespace(get_state_dict=lambda network: network.state_dict())
            save_epoch_checkpoint(path, model, 1, 1.5, config, vocab, 42, accelerator)
            before = path.read_bytes()
            restored = torch.nn.Linear(2, 1)

            old_result = load_checkpoint(path, restored)
            epoch, train_loss, val_loss, metadata = load_checkpoint(path, restored, return_metadata=True)
            self.assertEqual(old_result, (epoch, train_loss, val_loss))
            self.assertEqual(metadata["model_config"], config)
            self.assertEqual(metadata["vocab_state"], vocab.to_state())
            self.assertEqual(metadata["seed"], 42)
            self.assertNotIn("model_state_dict", metadata)
            self.assertEqual(path.read_bytes(), before)
            for name, parameter in model.state_dict().items():
                torch.testing.assert_close(restored.state_dict()[name], parameter, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
