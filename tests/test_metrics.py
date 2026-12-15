"""SPICE subgroup averages and their serialization alongside existing metrics."""

import importlib
import io
import json
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd

from src.shared import metrics


class SpiceSubgroupTests(unittest.TestCase):
    def compute(self, root, details):
        predictions_path = root / "predictions.json"
        split_path = root / "test.parquet"
        predictions_path.write_text(json.dumps([
            {"imgid": index, "caption": "a dog"} for index in range(len(details))
        ]))
        pd.DataFrame({"imgid": range(len(details)), "all_raws": [["a dog"]] * len(details)}).to_parquet(split_path)
        scorers = {
            "Bleu": ([.1, .2, .3, .4], []), "Meteor": (.2, []), "Rouge": (.3, []),
            "Cider": (1.2, []), "Spice": (.33, details),
        }
        with ExitStack() as patches, redirect_stdout(io.StringIO()):
            tokenizer = SimpleNamespace(tokenize=lambda rows: {
                image_id: [item["caption"] for item in captions] for image_id, captions in rows.items()
            })
            patches.enter_context(patch.object(metrics, "PTBTokenizer", return_value=tokenizer))
            score_calls = {}
            for name, result in scorers.items():
                score_calls[name] = Mock(return_value=result)
                patches.enter_context(patch.object(metrics, name, return_value=SimpleNamespace(compute_score=score_calls[name])))
            result = metrics.compute_metrics(predictions_path, split_path)
        self.assertTrue(all(call.call_count == 1 for call in score_calls.values()))
        return result

    def test_average_valid_image_f1_without_recomputing_or_changing_existing_metrics(self):
        details = [
            {"Object": {"f": .8}, "Attribute": {"f": .2}, "Relation": {"f": 1.0}},
            {"Object": {"f": .4}, "Attribute": {"f": float("nan")}, "Relation": {"f": 0.0}},
            {"Object": {"f": .6}, "Attribute": {"f": .8}, "Relation": {"f": float("nan")}},
        ]
        with tempfile.TemporaryDirectory() as directory:
            result = self.compute(Path(directory), details)
        self.assertAlmostEqual(result["SPICE_Object_Macro_F1"], .6)
        self.assertAlmostEqual(result["SPICE_Attribute_Macro_F1"], .5)
        self.assertAlmostEqual(result["SPICE_Relation_Macro_F1"], .5)
        self.assertEqual({key: value for key, value in result.items() if not key.endswith("_F1")}, {
            "BLEU_1": .1, "BLEU_2": .2, "BLEU_3": .3, "BLEU_4": .4,
            "METEOR": .2, "ROUGE_L": .3, "CIDEr": 1.2, "SPICE": .33,
        })
        json.dumps(result, allow_nan=False)

    def test_undefined_groups_are_saved_as_null_and_displayed_as_na(self):
        details = [{"Object": {"f": 1.0}, "Attribute": {"f": float("nan")}, "Relation": {"f": float("nan")}}]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = self.compute(root, details)
            self.assertIsNone(result["SPICE_Attribute_Macro_F1"])
            self.assertIsNone(result["SPICE_Relation_Macro_F1"])
            self.assertIsNone(json.loads(json.dumps(result, allow_nan=False))["SPICE_Attribute_Macro_F1"])

            evaluate = importlib.import_module("script.shared.evaluate")
            chair_details = root / "chair_details.json"
            chair_details.write_text(json.dumps({"overall_metrics": {"CHAIRs": .05, "CHAIRi": .03}}))
            output = io.StringIO()
            with patch.multiple(evaluate, METRICS_PATH=root / "metrics.json", CHAIR_DETAILS_PATH=chair_details,
                                CHAIR_CACHE_PATH=root / "chair.pkl", PREDICTIONS_PATH=root / "predictions.json",
                                TEST_DF_PATH=root / "test.parquet"), \
                    patch.object(evaluate, "compute_metrics", return_value=result) as compute_metrics, \
                    patch.object(evaluate.subprocess, "run") as run_chair, redirect_stdout(output):
                evaluate.main([])
                compute_metrics.assert_called_once_with(root / "predictions.json", root / "test.parquet")
                run_chair.assert_called_once()
            saved = json.loads((root / "metrics.json").read_text())
            self.assertEqual(saved["SPICE_Object_Macro_F1"], 1.0)
            self.assertIsNone(saved["SPICE_Attribute_Macro_F1"])
            self.assertIsNone(saved["SPICE_Relation_Macro_F1"])
            self.assertEqual(saved["CHAIRs"], .05)
            self.assertEqual(saved["CHAIRi"], .03)
            self.assertIn("N/A", output.getvalue())

    def test_custom_references_skip_chair_without_reading_or_creating_chair_files(self):
        evaluate = importlib.import_module("script.shared.evaluate")
        result = {"CIDEr": 1.2, "SPICE_Attribute_Macro_F1": None}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            references_path = root / "flickr30k_test_df.parquet"
            chair_directory = root / "unused_chair"
            output = io.StringIO()
            with patch.multiple(evaluate, METRICS_PATH=root / "metrics.json",
                                CHAIR_DETAILS_PATH=chair_directory / "chair_details.json",
                                CHAIR_CACHE_PATH=chair_directory / "chair.pkl",
                                COCO_ANNOTATIONS_DIR=root / "missing_annotations",
                                PREDICTIONS_PATH=root / "predictions.json"), \
                    patch.object(evaluate, "compute_metrics", return_value=result) as compute_metrics, \
                    patch.object(evaluate.subprocess, "run") as run_chair, redirect_stdout(output):
                evaluate.main(["--skip-chair", "--reference-df", str(references_path)])
                compute_metrics.assert_called_once_with(root / "predictions.json", references_path)
                run_chair.assert_not_called()

            saved = json.loads((root / "metrics.json").read_text())
            self.assertEqual(saved, result)
            self.assertFalse(chair_directory.exists())
            self.assertIn(str(references_path), output.getvalue())
            self.assertNotIn("Saved CHAIR details", output.getvalue())
            self.assertIn("N/A", output.getvalue())


if __name__ == "__main__":
    unittest.main()
