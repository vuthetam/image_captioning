"""Online caption retrieval and optional ITM reranking, independent of captioners."""

from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from src.shared.dataset import rag_caption_order


class OnlineCaptionRetriever:
    """Return selected metadata records per query image, in CLIP or ITM order.

    Query images are external to the KB: numeric imgid equality is not used to
    exclude records. Pass metadata_columns to load only fields the caller needs.
    """

    def __init__(self, index_path: Path, metadata_path: Path, candidate_top_k: int, top_k: int,
                 caption_sort_by: str, itm_scorer=None, itm_image_batch_size=2, metadata_columns=None):
        if top_k < 1 or candidate_top_k < top_k:
            raise ValueError("Require 1 <= TOP_K_CAPTIONS <= I2T_RETRIEVAL_TOP_K.")
        if caption_sort_by not in {"clip", "itm"}:
            raise ValueError("caption_sort_by must be 'clip' or 'itm'.")
        if caption_sort_by == "itm" and itm_scorer is None:
            raise ValueError("ITM sorting requires a BLIP ITM scorer.")
        if itm_image_batch_size < 1:
            raise ValueError("BLIP ITM image batch size must be positive.")

        self.index = faiss.read_index(str(index_path))
        columns = None if metadata_columns is None else list(dict.fromkeys(["caption", *metadata_columns]))
        self.metadata = pd.read_parquet(metadata_path, columns=columns)
        if "caption" not in self.metadata.columns:
            raise ValueError("KB metadata must contain a caption column.")
        if self.index.ntotal != len(self.metadata) or self.index.ntotal < top_k:
            raise ValueError("FAISS index and KB metadata must align and contain enough captions.")
        if self.index.metric_type != faiss.METRIC_INNER_PRODUCT:
            raise ValueError("The caption index must use inner-product similarity.")
        self.candidate_top_k = min(candidate_top_k, self.index.ntotal)
        self.top_k = top_k
        self.caption_sort_by = caption_sort_by
        self.itm_scorer = itm_scorer
        self.itm_image_batch_size = itm_image_batch_size

    def retrieve(self, image_embeddings, image_paths):
        """Return [query image][selected caption record], retaining metadata fields."""
        features = np.array(image_embeddings.detach().float().cpu().numpy(), dtype=np.float32, copy=True)
        if features.shape != (len(image_paths), self.index.d) or not np.isfinite(features).all():
            raise ValueError("Query image embeddings must align with paths and the FAISS dimension.")
        faiss.normalize_L2(features)
        _, indices = self.index.search(features, self.candidate_top_k)
        if (indices < 0).any() or (indices >= len(self.metadata)).any():
            raise ValueError("FAISS returned invalid caption indices.")

        record_groups = [self.metadata.iloc[group].to_dict("records") for group in indices]
        score_groups = [None] * len(record_groups)
        if self.caption_sort_by == "itm":
            for start in range(0, len(record_groups), self.itm_image_batch_size):
                stop = start + self.itm_image_batch_size
                captions = [[record["caption"] for record in group] for group in record_groups[start:stop]]
                scores = self.itm_scorer.score_batch(image_paths[start:stop], captions)
                if len(scores) != len(captions):
                    raise ValueError("ITM must return one score group per query image.")
                score_groups[start:stop] = scores

        selected_record_groups = []
        for records, scores in zip(record_groups, score_groups):
            order = rag_caption_order(len(records), self.caption_sort_by, scores)
            selected_records = [records[index] for index in order[:self.top_k]]
            selected_record_groups.append(selected_records)
        return selected_record_groups
