import torch
from transformers import AutoTokenizer, CLIPTextModelWithProjection

from src.shared.cues.dataset import normalize_cue
from src.shared.utils import extract_global_embedding


class CachedCLIPCueEncoder:
    """Frozen CLIP text tower with an optional lazy, process-local CPU cache.

    Keep this object outside the trainable captioner so pretrained weights and
    cache entries are not included in its optimizer or checkpoints.
    """

    def __init__(self, model_id: str, device, batch_size: int = 128, use_cache: bool = True):
        if batch_size < 1:
            raise ValueError("Cue text batch size must be positive.")
        self.model_id = model_id
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.use_cache = use_cache
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = CLIPTextModelWithProjection.from_pretrained(model_id)
        self.model = self.model.to(device=self.device, dtype=torch.float32).eval().requires_grad_(False)
        self.output_dim = self.model.config.projection_dim
        self.cache: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def encode(self, cues_per_sample):
        """Encode batch cues, reusing earlier embeddings only when use_cache=True.

        No L2 normalization is applied. The cache stores only the frozen CLIP
        output, before the captioner's trainable Linear/LayerNorm projector.
        Without caching, unique batch strings are encoded again on every call.
        Empty sample lists return masked padding, or zero cue slots if all are empty.
        """
        groups = [[normalize_cue(cue) for cue in cues] for cues in cues_per_sample]
        if not groups:
            raise ValueError("Cue batch must contain at least one sample.")
        if any(not cue for cues in groups for cue in cues):
            raise ValueError("Empty cue strings must be removed before CLIP encoding.")
        # Without a persistent cache, this lookup exists only for the current batch.
        embeddings_by_cue = self.cache if self.use_cache else {}
        missing = list(dict.fromkeys(cue for cues in groups for cue in cues if cue not in embeddings_by_cue))
        self.model.eval()
        # Cache values should not depend on the training loop's autocast context.
        with torch.autocast(device_type=self.device.type, enabled=False):
            for start in range(0, len(missing), self.batch_size):
                texts = missing[start:start + self.batch_size]
                tokens = self.tokenizer(texts, padding=True, truncation=False, return_tensors="pt")
                if tokens["input_ids"].shape[1] > self.model.config.max_position_embeddings:
                    raise ValueError("A cue exceeds the CLIP text context length; it was not truncated.")
                tokens = {key: value.to(self.device) for key, value in tokens.items()}
                output = self.model(**tokens)
                embeddings = extract_global_embedding(output)
                embeddings = embeddings.detach().float().cpu()
                if embeddings.shape != (len(texts), self.output_dim) or not torch.isfinite(embeddings).all():
                    raise ValueError("CLIP returned invalid cue embeddings.")
                for text, embedding in zip(texts, embeddings):
                    embeddings_by_cue[text] = embedding.clone()

        max_cues = max(map(len, groups))
        cue_features = torch.zeros(len(groups), max_cues, self.output_dim, dtype=torch.float32)
        cue_mask = torch.zeros(len(groups), max_cues, dtype=torch.bool)
        for index, cues in enumerate(groups):
            if not cues:
                continue
            cue_features[index, :len(cues)] = torch.stack([embeddings_by_cue[cue] for cue in cues])
            cue_mask[index, :len(cues)] = True
        cue_features = cue_features.to(self.device)
        cue_mask = cue_mask.to(self.device)

        return cue_features, cue_mask
