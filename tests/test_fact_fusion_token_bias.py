"""Offline token gates, shared embeddings, beam routing and one-batch scripts."""

import copy
import importlib
import json
import math
from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from accelerate import Accelerator
import h5py
import pandas as pd
import torch
from torch import nn

from src.semantic_cue_fusion.models import SemanticCueFusionCaptioner
from src.fact_fusion_token_bias.inference_rag import _TokenBiasBeamDecoder
from src.fact_fusion_token_bias.model import FactFusionTokenBiasCaptioner
from src.fact_fusion_token_bias.tokenizer import encode_candidate_token_ids
from src.shared.decoder import TransformerCaptionDecoder
from src.shared.cues.encoder import CachedCLIPCueEncoder
from src.shared.inference import beam_search
from src.shared.utils import setup_reproducibility
from src.shared.vocabulary import Vocabulary
from test_semantic_cue_fusion import TinyTokenizer, close_loader_stores, tiny_clip, write_context


def vocabulary():
    vocab = Vocabulary(freq_threshold=1)
    vocab.build_vocabulary([["a", "mans", "blue", "green", "shirt", "dog", "tree", "red", "on", "grass", "horse"]])
    return vocab


def make_model(initial_alpha=0.1):
    return FactFusionTokenBiasCaptioner(
        vocab_size=len(vocabulary()), d_model=16, nheads=2, nlayers=1, dropout=0.,
        max_length=6, pad_idx=0, visual_feature_dim=6, cue_feature_dim=8,
        initial_alpha=initial_alpha,
    )


def model_inputs(device="cpu"):
    vocab = vocabulary()
    cues = [["dog", "red dog", "dog on grass"], ["tree"]]
    candidate_ids, candidate_mask = encode_candidate_token_ids(cues, vocab, device)
    input_ids = torch.tensor([
        [vocab.sos_idx(), vocab.stoi["red"], vocab.stoi["dog"], vocab.eos_idx(), 0],
        [vocab.sos_idx(), vocab.stoi["tree"], vocab.eos_idx(), 0, 0],
    ], device=device)
    return dict(
        visual_inputs=torch.randn(2, 4, 6, device=device),
        input_ids=input_ids, attention_mask=input_ids.ne(0),
        cue_features=torch.randn(2, 3, 8, device=device),
        cue_attention_mask=torch.tensor([[True, True, True], [True, False, False]], device=device),
        candidate_token_ids=candidate_ids, candidate_token_mask=candidate_mask,
    )


class TokenBiasTests(unittest.TestCase):
    def test_candidates_deduplicate_globally_and_filter_specials_oov(self):
        vocab = vocabulary()
        cues = [["Dog dog", "red dog", "dog on grass", "A man's blue-green shirt, man’s!",
                  "<sos> <eos> <pad> <unk> unknownword"], ["unknownword"]]
        ids, mask = encode_candidate_token_ids(cues, vocab, "cpu")
        expected = ["dog", "red", "on", "grass", "a", "mans", "blue", "green", "shirt"]
        self.assertEqual(vocab.decode(ids[0][mask[0]].tolist()), expected)
        self.assertEqual(ids[0][mask[0]].unique().numel(), len(expected))
        self.assertFalse(mask[1].any())
        self.assertTrue(ids[1].eq(vocab.pad_idx()).all())
        empty_ids, empty_mask = encode_candidate_token_ids([["unknownword"]], vocab, "cpu")
        self.assertEqual(tuple(empty_ids.shape), (1, 1))
        self.assertFalse(empty_mask.any())
        with self.assertRaisesRegex(ValueError, "at least one"):
            encode_candidate_token_ids([[]], vocab, "cpu")

    def test_bias_and_gradients_match_concat_reference_using_decoder_embedding(self):
        setup_reproducibility(42)
        decoder, vocab = make_model().decoder, vocabulary()
        hidden = torch.randn(2, 3, 16, requires_grad=True)
        ids, mask = encode_candidate_token_ids([["red dog", "horse dog"], ["tree"]], vocab, "cpu")
        actual = decoder.compute_bias(hidden, ids, mask)
        expected = torch.zeros_like(actual)
        for b in range(2):
            for t in range(3):
                for token_id in ids[b][mask[b]]:
                    token_embedding = decoder.embedding(token_id)
                    gate = decoder.token_gate_mlp(torch.cat([hidden[b, t], token_embedding])).squeeze()
                    expected[b, t, token_id] = gate
        torch.testing.assert_close(actual, expected)
        self.assertEqual(actual[:, :, :4].count_nonzero().item(), 0)
        self.assertEqual(sum(isinstance(module, nn.Embedding) for module in decoder.modules()), 1)

        parameters = [hidden, decoder.embedding.weight, *decoder.token_gate_mlp.parameters(), decoder.raw_alpha]
        actual_grads = torch.autograd.grad((decoder.alpha * actual).sum(), parameters)
        expected_grads = torch.autograd.grad((decoder.alpha * expected).sum(), parameters)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual_grad, expected_grad, atol=1e-6, rtol=1e-5)
        # This test only calls compute_bias: the embedding gradient comes from the gate branch.
        self.assertGreater(actual_grads[1][vocab.stoi["horse"]].abs().sum().item(), 0)

    def test_candidate_padding_does_not_change_bias(self):
        decoder, vocab = make_model().decoder, vocabulary()
        ids, mask = encode_candidate_token_ids([["dog red grass"], ["tree"]], vocab, "cpu")
        hidden = torch.randn(2, 3, 16)
        expected = decoder.compute_bias(hidden, ids, mask)
        altered_ids = ids.clone()
        altered_ids[~mask] = vocab.stoi["horse"]
        torch.testing.assert_close(decoder.compute_bias(hidden, altered_ids, mask), expected)
        self.assertEqual(expected[:, :, vocab.stoi["horse"]].count_nonzero().item(), 0)

    def test_fusion_zero_alpha_and_teacher_forcing_match_cue_rag(self):
        setup_reproducibility(42)
        model, values = make_model().eval(), model_inputs()
        base = SemanticCueFusionCaptioner(len(vocabulary()), 16, 2, 1, 0., 6, 0, 6, 8).eval()
        base.load_state_dict({name: value for name, value in model.state_dict().items()
                              if name in base.state_dict()})
        base_values = {name: value for name, value in values.items() if not name.startswith("candidate_")}
        with torch.no_grad():
            memory = model.encode_memory(values["visual_inputs"], values["cue_features"], values["cue_attention_mask"])
            original = base.encode_memory(values["visual_inputs"], values["cue_features"], values["cue_attention_mask"])
            torch.testing.assert_close(memory, original, rtol=0, atol=0)
            with_cls = model.encode_memory(values["visual_inputs"], values["cue_features"], values["cue_attention_mask"], True)
            self.assertEqual(with_cls.size(1), memory.size(1) + 1)
            model.decoder.raw_alpha.fill_(-1000)
            torch.testing.assert_close(model(**values), base(**base_values), rtol=0, atol=0)
            model.decoder.raw_alpha.fill_(math.log(math.expm1(0.1)))
        model.train()
        logits = model(**values)
        self.assertEqual(logits.size(1), values["input_ids"].size(1) - 1)
        loss = nn.functional.cross_entropy(logits.flatten(0, 1), values["input_ids"][:, 1:].flatten(), ignore_index=0)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                            for parameter in model.parameters()))
        self.assertGreater(model.decoder.raw_alpha.grad.abs().item(), 0)
        self.assertGreater(model.decoder.token_gate_mlp[0].weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.cue_projector[0].weight.grad.abs().sum().item(), 0)

    def test_all_oov_uses_base_logits_and_keeps_gate_in_autograd(self):
        model, values = make_model().eval(), model_inputs()
        values["candidate_token_mask"].zero_()
        with torch.no_grad():
            memory = model.encode_memory(values["visual_inputs"], values["cue_features"], values["cue_attention_mask"])
            expected = TransformerCaptionDecoder.forward(
                model.decoder, values["input_ids"][:, :-1], memory, values["attention_mask"][:, :-1],
            )
            torch.testing.assert_close(model(**values), expected, rtol=0, atol=0)
        model.train()
        model(**values).sum().backward()
        for parameter in model.decoder.token_gate_mlp.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertEqual(parameter.grad.count_nonzero().item(), 0)
        self.assertIsNotNone(model.decoder.raw_alpha.grad)
        self.assertEqual(model.decoder.raw_alpha.grad.item(), 0)

    def test_initial_alpha_default_override_and_validation(self):
        self.assertAlmostEqual(make_model().decoder.alpha.item(), 0.1, places=6)
        self.assertAlmostEqual(make_model(initial_alpha=0.35).decoder.alpha.item(), 0.35, places=6)
        for initial_alpha in (0, -.1, float("inf"), float("nan")):
            with self.subTest(initial_alpha=initial_alpha), self.assertRaisesRegex(ValueError, "positive"):
                make_model(initial_alpha=initial_alpha)

    def test_beam_candidates_stay_with_each_image_and_use_last_step(self):
        setup_reproducibility(42)
        model, vocab = make_model().eval(), vocabulary()
        with torch.no_grad():
            model.decoder.out_fc.weight.zero_()
            model.decoder.out_fc.bias.fill_(-4)
            model.decoder.out_fc.bias[vocab.eos_idx()] = 0
            for parameter in model.decoder.token_gate_mlp.parameters():
                parameter.zero_()
            model.decoder.raw_alpha.fill_(20)
            ids, mask = encode_candidate_token_ids([["dog"], ["tree"], ["unknownword"]], vocab, "cpu")
            memory = model.encode_memory(torch.randn(3, 4, 6), torch.randn(3, 1, 8), torch.ones(3, 1))
            adapter = _TokenBiasBeamDecoder(model.decoder, ids, mask, 3)
            sequences = beam_search(adapter, memory, vocab, 3, 6)
            self.assertTrue(sequences[0, 1:].eq(vocab.stoi["dog"]).all())
            self.assertTrue(sequences[1, 1:].eq(vocab.stoi["tree"]).all())
            self.assertEqual(sequences[2, 1].item(), vocab.eos_idx())
            self.assertTrue(sequences[2, 2:].eq(vocab.pad_idx()).all())
            prefix = torch.tensor([[1, vocab.stoi["dog"]], [1, vocab.stoi["tree"]], [1, 2]])
            kwargs = dict(memory=memory, candidate_token_ids=ids, candidate_token_mask=mask)
            full = model.decoder(prefix, **kwargs)
            last = model.decoder(prefix, return_last_step_only=True, **kwargs)
            torch.testing.assert_close(last, full[:, -1:])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_fp16_one_batch_forward_backward_and_search(self):
        setup_reproducibility(42)
        model, values = make_model().cuda(), model_inputs("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(**values)
            loss = nn.functional.cross_entropy(logits.flatten(0, 1), values["input_ids"][:, 1:].flatten(), ignore_index=0)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                            for parameter in model.parameters()))
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            model.eval()
            memory = model.encode_memory(values["visual_inputs"], values["cue_features"], values["cue_attention_mask"])
            adapter = _TokenBiasBeamDecoder(model.decoder, values["candidate_token_ids"], values["candidate_token_mask"], 2)
            sequences = beam_search(adapter, memory, vocabulary(), 2, 6)
        self.assertEqual(tuple(sequences.shape), (2, 6))


class TokenBiasScriptTests(unittest.TestCase):
    def test_one_batch_train_val_generate_and_checkpoint(self):
        setup_reproducibility(42)
        train = importlib.import_module("script.fact_fusion_token_bias.train")
        generate = importlib.import_module("script.fact_fusion_token_bias.generate_captions")
        accelerator = Accelerator(cpu=True)
        with tempfile.TemporaryDirectory() as directory, ExitStack() as cleanup:
            root = Path(directory)
            context, features, split, test_split = [root / name for name in ("contexts.parquet", "features.h5", "train.parquet", "test.parquet")]
            rows = [
                dict(imgid=7, captions=["outside", "best"], itm_scores=[.1, .9],
                     object_texts=[["outside"], ["dog"]], attribute_texts=[[], ["red dog"]],
                     triplet_texts=[[], ["dog on grass"]]),
                dict(imgid=8, captions=["tree"], itm_scores=[.5], object_texts=[["tree"]],
                     attribute_texts=[[]], triplet_texts=[[]]),
            ]
            write_context(context, rows)
            with h5py.File(features, "w") as handle:
                handle["imgids"] = [7, 8]
                handle["features"] = torch.randn(2, 4, 6).numpy()
            pd.DataFrame({"imgid": [7, 8], "tokens": [["red", "dog"], ["tree"]]}).to_parquet(split, index=False)
            pd.DataFrame({"imgid": [7, 8], "cocoid": [101, 202]}).to_parquet(test_split, index=False)
            common = dict(
                SEED=42, BATCH_SIZE=2, NUM_WORKERS=0, DMODEL=16, NHEADS=2, NLAYERS=1,
                DROPOUT=0., MAX_LENGTH=6, CUE_FUSION_NLAYERS=1, CUE_TEXT_BATCH_SIZE=2,
                VISUAL_ENCODER_MODEL="test/clip", TEXT_RAG_CAPTION_SORT_BY="itm", TOP_K_CAPTIONS=1,
                VOCAB_PATH=vocabulary().save(root / "vocab.json"), BEST_CHECKPOINT_PATH=root / "best.pth",
                RUN_MODE="fact_fusion_token_bias_test",
            )
            training = dict(common, NUM_EPOCHS=1, LAST_CHECKPOINT_PATH=root / "last.pth",
                            TRAIN_DF_PATH=split, VAL_CAPTION_DF_PATH=split, TRAIN_I2T_PATH=context, VAL_I2T_PATH=context,
                            TRAIN_VISUAL_FEATURES_PATH=features, VAL_VISUAL_FEATURES_PATH=features)
            generation = dict(common, ROOT_DIR=root, BEAM_SIZE=2, PREDICTIONS_PATH=root / "predictions.json",
                              TEST_DF_PATH=test_split, TEST_I2T_PATH=context, TEST_VISUAL_FEATURES_PATH=features)
            encoders = []
            tokenizer, text_model = TinyTokenizer(), tiny_clip()
            initial_text = copy.deepcopy(text_model.state_dict())

            def make_encoder(*args):
                encoder = CachedCLIPCueEncoder(*args)
                encoders.append(encoder)
                return encoder

            cleanup.enter_context(patch.multiple(train, **training))
            cleanup.enter_context(patch.multiple(generate, **generation))
            cleanup.enter_context(patch.object(train, "Accelerator", return_value=accelerator))
            cleanup.enter_context(patch.object(generate, "Accelerator", return_value=accelerator))
            cleanup.enter_context(patch("src.shared.cues.encoder.AutoTokenizer.from_pretrained", return_value=tokenizer))
            cleanup.enter_context(patch("src.shared.cues.encoder.CLIPTextModelWithProjection.from_pretrained", return_value=text_model))
            cleanup.enter_context(patch.object(train, "CachedCLIPCueEncoder", side_effect=make_encoder))
            cleanup.enter_context(patch.object(generate, "CachedCLIPCueEncoder", side_effect=make_encoder))
            cleanup.enter_context(patch("os._exit"))
            cleanup.callback(close_loader_stores, accelerator)
            train.main()
            checkpoint = torch.load(common["BEST_CHECKPOINT_PATH"], weights_only=True)
            self.assertEqual(checkpoint["global_step"], 1)
            state = checkpoint["model_state_dict"]
            self.assertIn("decoder.raw_alpha", state)
            self.assertIn("decoder.token_gate_mlp.0.weight", state)
            self.assertEqual([name for name in state if name.endswith("embedding.weight")], ["decoder.embedding.weight"])
            self.assertEqual(len(encoders[0].cache), 4)
            self.assertEqual(len(tokenizer.calls), 2)
            with patch("src.fact_fusion_token_bias.inference_rag.beam_search", wraps=beam_search) as search:
                generate.main()
            self.assertEqual(search.call_count, 1)
            self.assertEqual(tuple(search.call_args.args[1].shape), (2, 3, 16))
            predictions = json.loads(generation["PREDICTIONS_PATH"].read_text(encoding="utf-8"))
            self.assertEqual([row["imgid"] for row in predictions], [7, 8])
            self.assertEqual([row["cocoid"] for row in predictions], [101, 202])
            self.assertEqual(len(encoders[1].cache), 4)
            self.assertEqual(len(tokenizer.calls), 4)
            for name, value in text_model.state_dict().items():
                torch.testing.assert_close(value, initial_text[name], rtol=0, atol=0)
            self.assertTrue(all(parameter.grad is None for parameter in text_model.parameters()))


if __name__ == "__main__":
    unittest.main()
