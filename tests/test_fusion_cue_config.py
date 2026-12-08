"""Validate the environment settings used for cue-type ablations."""

import os
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


class FusionCueConfigTests(unittest.TestCase):
    def read_config(self, value):
        with tempfile.TemporaryDirectory() as directory:
            overrides = {
                name: directory for name in ["ARTIFACTS_DIR", "CHECKPOINTS_DIR", "RESULT_DIR",
                                              "VISUAL_FEATURES_DIR", "IMAGE_EMBEDDINGS_DIR"]
            }
            with patch.dict(os.environ, overrides), patch("dotenv.load_dotenv"):
                if value is None:
                    os.environ.pop("FUSION_CUE_TYPES", None)
                else:
                    os.environ["FUSION_CUE_TYPES"] = value
                return runpy.run_path(str(Path(__file__).resolve().parents[1] / "src/shared/config.py"))

    def test_default_and_subset_use_canonical_order(self):
        defaults = self.read_config(None)
        self.assertEqual(defaults["FUSION_CUE_TYPES"], ("objects", "attributes", "triplets"))
        self.assertEqual(defaults["FUSION_CUE_COLUMNS"], ("object_texts", "attribute_texts", "triplet_texts"))
        subset = self.read_config(" triplets, OBJECTS ")
        self.assertEqual(subset["FUSION_CUE_TYPES"], ("objects", "triplets"))
        self.assertEqual(subset["FUSION_CUE_COLUMNS"], ("object_texts", "triplet_texts"))
        self.assertEqual(self.read_config("attributes")["FUSION_CUE_COLUMNS"], ("attribute_texts",))

    def test_empty_unknown_and_duplicate_types_are_rejected(self):
        for value in ["", "objects,", "object", "objects,objects", "attributes,unknown"]:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "FUSION_CUE_TYPES"):
                self.read_config(value)


if __name__ == "__main__":
    unittest.main()
