"""One-batch Baseline training, offline checkpoint selection and generation."""

import importlib
import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import h5py
import pandas as pd
import torch
from accelerate import Accelerator

from src.shared.checkpoint import save_checkpoint
from src.shared.vocabulary import Vocabulary


class BaselineScriptTests(unittest.TestCase):
    def test_one_batch_train_select_generate_and_legacy_checkpoint(self):
        torch.set_num_threads(1)
        accelerator = Accelerator(cpu=True)
        train = importlib.import_module("script.baseline.train_save_epochs")
        select = importlib.import_module("script.baseline.select_checkpoint")
        generate = importlib.import_module("script.baseline.generate_captions")

        def close_datasets():
            for loader in accelerator._dataloaders:
                dataset = loader.dataset
                if dataset._h5_file is not None:
                    dataset._h5_file.close()
                    dataset._h5_file = None
            accelerator.free_memory()

        with tempfile.TemporaryDirectory() as directory, ExitStack() as cleanup:
            root = Path(directory)
            features, split, grouped = [root / name for name in ["features.h5", "train.parquet", "grouped.parquet"]]
            with h5py.File(features, "w") as handle:
                handle["imgids"] = [7, 8]
                handle["features"] = torch.randn(2, 4, 6).numpy()
            frame = pd.DataFrame({"imgid": [7, 8], "tokens": [["red", "dog"], ["tree"]]})
            frame.to_parquet(split, index=False)
            pd.DataFrame({
                "imgid": [7, 8], "cocoid": [101, 202],
                "all_raws": [["A red dog.", "A dog."], ["A tree."]],
            }).to_parquet(grouped, index=False)
            vocab = Vocabulary(freq_threshold=1)
            vocab.build_vocabulary(frame["tokens"])
            vocab_path = vocab.save(root / "vocab.json")
            common = dict(SEED=42, BATCH_SIZE=2, NUM_WORKERS=0, MAX_LENGTH=6, VOCAB_PATH=vocab_path)
            architecture = dict(DMODEL=16, NHEADS=2, NLAYERS=1, DROPOUT=0., VISUAL_ENCODER_MODEL="test/clip")
            settings = [
                (train, dict(common, **architecture, PROJECT_ROOT=root, RUN_MODE="baseline_test", NUM_EPOCHS=1,
                             RUN_CHECKPOINT_DIR=root / "checkpoints", TRAIN_DF_PATH=split,
                             TRAIN_VISUAL_FEATURES_PATH=features)),
                (select, dict(common, BEAM_SIZE=2, RUN_CHECKPOINT_DIR=root / "checkpoints",
                              BEST_CHECKPOINT_PATH=root / "best.pth", VAL_GROUPED_DF_PATH=grouped,
                              VAL_VISUAL_FEATURES_PATH=features)),
                (generate, dict(common, **architecture, PROJECT_ROOT=root, RUN_MODE="baseline_test", BEAM_SIZE=2,
                                BEST_CHECKPOINT_PATH=root / "best.pth", PREDICTIONS_PATH=root / "predictions.json",
                                TEST_DF_PATH=grouped, TEST_VISUAL_FEATURES_PATH=features)),
            ]
            for module, values in settings:
                cleanup.enter_context(patch.multiple(module, **values))
                cleanup.enter_context(patch.object(module, "Accelerator", return_value=accelerator))
            cleanup.enter_context(patch("os._exit"))
            cleanup.callback(close_datasets)

            with patch.object(train, "train_one_epoch", wraps=train.train_one_epoch) as train_epoch:
                train.main()
            self.assertEqual(train_epoch.call_count, 1)
            self.assertEqual(len(train_epoch.call_args.args[1]), 1)
            trained_model = accelerator.unwrap_model(train_epoch.call_args.args[0])
            self.assertTrue(any(parameter.grad is not None and parameter.grad.abs().sum() > 0
                                for parameter in trained_model.parameters()))
            path = root / "checkpoints/epoch_01.pth"
            checkpoint = torch.load(path, weights_only=True)
            self.assertEqual(checkpoint["epoch"], 1)
            self.assertEqual(checkpoint["seed"], 42)
            self.assertEqual(checkpoint["model_config"]["pipeline"], "baseline")
            self.assertFalse(checkpoint["model_config"]["include_cls_token"])
            self.assertEqual(checkpoint["vocab_state"], vocab.to_state())
            self.assertTrue(torch.isfinite(torch.tensor(checkpoint["train_loss"])))
            for key in ["optimizer_state_dict", "scheduler_state_dict", "best_val_loss"]:
                self.assertNotIn(key, checkpoint)
            self.assertFalse((root / "checkpoints/last_checkpoint.pth").exists())

            training_log = json.loads((root / "training_log.json").read_text())
            self.assertEqual(training_log["status"], "completed")
            self.assertEqual(training_log["model_config"], checkpoint["model_config"])
            self.assertEqual(training_log["training_config"]["num_workers"], 0)
            self.assertEqual(training_log["training_config"]["steps_per_epoch"], 1)
            self.assertEqual(training_log["training_config"]["global_batch_size"], 2)
            self.assertNotIn("rag_contexts_path", training_log["training_config"])
            self.assertEqual(training_log["captioner_params"], sum(parameter.numel() for parameter in trained_model.parameters()))
            self.assertEqual(training_log["trainable_params"], training_log["captioner_params"])
            self.assertEqual(training_log["epochs"][0]["train_loss"], checkpoint["train_loss"])
            self.assertGreaterEqual(training_log["total_epoch_seconds"], 0)
            self.assertIsNone(training_log["runtime"]["gpu_name"])
            self.assertEqual(training_log["runtime"]["num_gpus"], 0)
            with self.assertRaisesRegex(FileExistsError, "already exist"):
                train.main()
            self.assertEqual(json.loads((root / "training_log.json").read_text()), training_log)

            # Two candidates exercise selection without training a second epoch.
            checkpoint["epoch"] = 2
            torch.save(checkpoint, path.with_name("epoch_02.pth"))
            with patch.object(select.ValidationCider, "compute", side_effect=[.7, .9]) as compute, \
                    patch.object(select, "generate_captions", wraps=select.generate_captions) as select_generate:
                select.main()
            self.assertEqual(select_generate.call_count, 2)
            for call in select_generate.call_args_list:
                self.assertEqual(len(call.args[1]), 1)
                self.assertFalse(call.kwargs["include_cls_token"])
            for call in compute.call_args_list:
                self.assertEqual(set(call.args[0]), {7, 8})
            report = json.loads((root / "checkpoints/checkpoint_scores.json").read_text())
            self.assertEqual(report["best_epoch"], 2)
            self.assertEqual(report["best_CIDEr"], .9)
            self.assertEqual([row["CIDEr"] for row in report["epochs"]], [.7, .9])
            self.assertEqual(torch.load(root / "best.pth", weights_only=True)["epoch"], 2)

            def check_generation(expected_epoch):
                with patch.object(generate, "generate_captions", wraps=generate.generate_captions) as test_generate:
                    generate.main()
                self.assertEqual(test_generate.call_count, 1)
                self.assertEqual(len(test_generate.call_args.args[1]), 1)
                self.assertFalse(test_generate.call_args.kwargs["include_cls_token"])
                predictions = json.loads((root / "predictions.json").read_text())
                self.assertEqual([row["imgid"] for row in predictions], [7, 8])
                self.assertEqual([row["cocoid"] for row in predictions], [101, 202])
                self.assertTrue(all(isinstance(row["caption"], str) for row in predictions))
                inference_log = json.loads((root / "inference_log.json").read_text())
                self.assertEqual(inference_log["pipeline"], "baseline")
                self.assertEqual(inference_log["checkpoint_epoch"], expected_epoch)
                self.assertEqual(inference_log["num_images"], 2)
                self.assertEqual(inference_log["generation_config"]["num_workers"], 0)
                self.assertEqual(inference_log["measurement_scope"], "generation_with_precomputed_visual_features")
                self.assertGreater(inference_log["total_generation_seconds"], 0)
                self.assertAlmostEqual(inference_log["seconds_per_image"], inference_log["total_generation_seconds"] / 2)
                self.assertEqual(inference_log["runtime"]["num_gpus"], 0)
                self.assertIsNone(inference_log["runtime"]["gpu_name"])

            check_generation(expected_epoch=2)
            legacy_path = root / "legacy.pth"
            save_checkpoint(legacy_path, trained_model, None, 3, checkpoint["train_loss"], 1.0)
            with patch.object(generate, "BEST_CHECKPOINT_PATH", legacy_path):
                check_generation(expected_epoch=3)


if __name__ == "__main__":
    unittest.main()
