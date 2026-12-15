"""One-batch checks for mixed/empty cue batches and the projected-image fallback."""

from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from accelerate import Accelerator
import h5py
import pandas as pd
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from src.semantic_cue_fusion.dataset import RAGFeatureCaptionDataset
from src.semantic_cue_fusion.engine_rag import _step
from src.semantic_cue_fusion.inference_online import generate_captions_online
from src.semantic_cue_fusion.inference_rag import generate_captions
from src.shared.cues.dataset import collate_cue_batch
from src.shared.cues.encoder import CachedCLIPCueEncoder
from src.shared.inference import beam_search
from src.shared.vocabulary import Vocabulary
from tests.test_semantic_cue_fusion import captioner, close_loader_stores, tiny_clip, TinyTokenizer, write_context


def distributed_empty_cue_worker(rank, rendezvous):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=90))
    try:
        model = DistributedDataParallel(captioner(), find_unused_parameters=True)
        optimizer = torch.optim.SGD(model.parameters(), lr=.01)
        visual = torch.randn(2, 4, 6)
        # One query batch per rank: rank 0 bypasses all cue layers; rank 1 uses them.
        num_cues = 0 if rank == 0 else 1
        cues = torch.randn(2, num_cues, 8)
        valid = torch.ones(2, num_cues, dtype=torch.bool)
        ids = torch.tensor([[1, 4, 2, 0, 0, 0], [1, 5, 2, 0, 0, 0]])
        logits = model(visual, ids, ids.ne(0), cues, valid)
        loss = nn.functional.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten(), ignore_index=0)
        loss.backward()
        assert torch.isfinite(loss)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step()
        parameters = torch.cat([p.detach().flatten() for p in model.parameters()])
        gathered = [torch.empty_like(parameters) for _ in range(2)]
        dist.all_gather(gathered, parameters)
        torch.testing.assert_close(gathered[0], gathered[1], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


class EmptyCueTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)

    def test_dataset_retains_empty_triplets_without_changing_top_k(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as cleanup:
            root = Path(directory)
            context, features = root / "context.parquet", root / "features.h5"
            rows = [dict(imgid=1799, captions=["pizza cooked", "pizza on table"], itm_scores=[.9, .1],
                         object_texts=[["pizza"], ["pizza", "table"]], attribute_texts=[["cooked pizza"], []],
                         triplet_texts=[[], ["pizza on table"]])]
            write_context(context, rows)
            with h5py.File(features, "w") as store:
                store["imgids"] = [1799]
                store["features"] = torch.randn(1, 4, 6).numpy()
            vocab = Vocabulary(freq_threshold=1)
            vocab.build_vocabulary([["pizza"]])
            frame = pd.DataFrame({"imgid": [1799], "tokens": [["pizza"]]})
            dataset = RAGFeatureCaptionDataset(frame, vocab, features, context, 6, 1,
                                               cue_columns=("triplet_texts",))
            cleanup.callback(lambda: dataset.feature_store._h5_file.close())
            visual, ids, mask, cues = dataset[0]
            self.assertEqual(len(dataset), 1)
            self.assertEqual(cues, [])
            self.assertEqual(tuple(visual.shape), (4, 6))
            self.assertEqual(int(mask.sum()), 3)
            self.assertEqual(ids[1].item(), vocab.stoi["pizza"])
            with self.assertRaisesRegex(ValueError, "Missing cue contexts"):
                RAGFeatureCaptionDataset(pd.DataFrame({"imgid": [99], "tokens": [["pizza"]]}),
                                         vocab, features, context, 6, 1, cue_columns=("triplet_texts",))

    def test_empty_lists_skip_clip_and_preserve_padding_in_both_cache_modes(self):
        for use_cache in (False, True):
            with self.subTest(use_cache=use_cache):
                tokenizer = TinyTokenizer()
                with patch("src.shared.cues.encoder.AutoTokenizer.from_pretrained", return_value=tokenizer), \
                        patch("src.shared.cues.encoder.CLIPTextModelWithProjection.from_pretrained", return_value=tiny_clip()):
                    encoder = CachedCLIPCueEncoder("tiny", "cpu", use_cache=use_cache)
                features, valid = encoder.encode([[], ["dog on grass"], []])
                self.assertEqual(valid.tolist(), [[False], [True], [False]])
                self.assertEqual(features[[0, 2]].count_nonzero().item(), 0)
                self.assertEqual(tokenizer.calls, [["dog on grass"]])
                empty_features, empty_mask = encoder.encode([[], [], []])
                self.assertEqual(tuple(empty_features.shape), (3, 0, 8))
                self.assertEqual(tuple(empty_mask.shape), (3, 0))
                self.assertEqual(tokenizer.calls, [["dog on grass"]])
                with self.assertRaisesRegex(ValueError, "Empty cue strings"):
                    encoder.encode([["   "]])

    def test_mixed_fusion_matches_individual_samples_and_nonempty_path_is_unchanged(self):
        model = captioner(fusion_layers=2).eval()
        visual, cues = torch.randn(3, 4, 6), torch.randn(3, 2, 8)
        valid = torch.tensor([[False, False], [True, False], [False, False]])
        for include_cls in (False, True):
            with self.subTest(include_cls=include_cls), torch.no_grad():
                memory = model.encode_memory(visual, cues, valid, include_cls_token=include_cls)
                tokens = visual if include_cls else visual[:, 1:]
                torch.testing.assert_close(memory[[0, 2]], model.visual_projector(tokens)[[0, 2]], rtol=0, atol=0)
                active = model.encode_memory(visual[1:2], cues[1:2], valid[1:2], include_cls_token=include_cls)
                torch.testing.assert_close(memory[1:2], active)
                self.assertTrue(torch.isfinite(memory).all())
        valid = torch.ones(3, 2, dtype=torch.bool)
        with torch.no_grad():
            expected = model.visual_projector(visual[:, 1:])
            cue_memory = model.cue_projector(cues)
            for block in model.fusion:
                expected = block(expected, cue_memory, ~valid)
            torch.testing.assert_close(model.encode_memory(visual, cues, valid), expected, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "align"):
            model.encode_memory(visual, cues, torch.ones(3, 1, dtype=torch.bool))

    def test_one_batch_train_and_offline_online_generation_with_empty_samples(self):
        for all_empty in (False, True):
            with self.subTest(all_empty=all_empty), ExitStack() as cleanup:
                accelerator = Accelerator(cpu=True)
                cleanup.callback(close_loader_stores, accelerator)
                tokenizer = TinyTokenizer()
                cleanup.enter_context(patch("src.shared.cues.encoder.AutoTokenizer.from_pretrained", return_value=tokenizer))
                cleanup.enter_context(patch("src.shared.cues.encoder.CLIPTextModelWithProjection.from_pretrained", return_value=tiny_clip()))
                encoder = CachedCLIPCueEncoder("tiny", "cpu")
                vocab = Vocabulary(freq_threshold=1)
                vocab.build_vocabulary([["dog", "on", "grass"]])
                model = captioner(len(vocab), vocab.pad_idx())
                visual = torch.randn(2, 4, 6)
                cue_groups = [[], [] if all_empty else ["dog on grass"]]
                ids, mask = vocab.encode_from_tokens(["dog"], 6)
                samples = [(visual[i], torch.tensor(ids), torch.tensor(mask), cues) for i, cues in enumerate(cue_groups)]
                train_loader = DataLoader(samples, batch_size=2, num_workers=0, collate_fn=collate_cue_batch)
                batch = next(iter(train_loader))
                loss, tokens = _step(model, batch, encoder, vocab.pad_idx(), torch.device("cpu"))
                (loss / tokens).backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertEqual(tokens.item(), 4)
                self.assertIsNotNone(model.visual_projector[0].weight.grad)
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
                if all_empty:
                    self.assertEqual(tokenizer.calls, [])
                    self.assertTrue(all(p.grad is None for p in model.fusion.parameters()))
                model.eval()
                offline_loader = DataLoader([(visual[i], cues, i) for i, cues in enumerate(cue_groups)],
                                             batch_size=2, num_workers=0, collate_fn=collate_cue_batch)
                offline = generate_captions(model, offline_loader, vocab, 2, 6, accelerator, encoder)
                online_samples = [({"visual_pixels": visual[i], "retrieval_pixels": torch.ones(3)}, i) for i in range(2)]
                online_loader = DataLoader(online_samples, batch_size=2, num_workers=0)
                records = [[{"caption": "retrieved", "triplet_texts": cues}] for cues in cue_groups]
                retriever = SimpleNamespace(retrieve=lambda embeddings, paths: records)
                online = generate_captions_online(model, online_loader, vocab, nn.Identity(), nn.Identity(),
                                                  retriever, encoder, {i: Path(f"{i}.jpg") for i in range(2)},
                                                  accelerator, beam_size=2, max_length=6, show_progress=False,
                                                  cue_columns=("triplet_texts",))
                self.assertEqual(online, offline)
                self.assertEqual(set(online), {0, 1})
                with torch.no_grad():
                    expected = beam_search(model.decoder, model.visual_projector(visual[:, 1:]),
                                           vocab, beam_size=2, max_length=6)
                self.assertEqual(online[0], vocab.decode(expected[0].tolist(), skip_special_tokens=True))

    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "Gloo is unavailable")
    def test_two_cpu_ranks_with_one_rank_without_any_cues(self):
        with tempfile.TemporaryDirectory() as directory:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            mp.spawn(distributed_empty_cue_worker, args=(rendezvous,), nprocs=2, join=True)


if __name__ == "__main__":
    unittest.main()
