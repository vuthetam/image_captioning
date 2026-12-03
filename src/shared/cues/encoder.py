import torch
from transformers import AutoTokenizer, CLIPTextModelWithProjection

from src.shared.cues.dataset import normalize_cue
from src.shared.utils import extract_global_embedding


class CachedCLIPCueEncoder:
    """Frozen CLIP text tower with a lazy, process-local CPU cache.

    Keep this object outside the trainable captioner so pretrained weights and
    cache entries are not included in its optimizer or checkpoints.
    """

    def __init__(self, model_id: str, device, batch_size: int = 128):
        if batch_size < 1:
            raise ValueError("Cue text batch size must be positive.")
        self.model_id = model_id
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = CLIPTextModelWithProjection.from_pretrained(model_id)
        self.model = self.model.to(device=self.device, dtype=torch.float32).eval().requires_grad_(False)
        self.output_dim = self.model.config.projection_dim
        self.cache: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def encode(self, cues_per_sample):
        """Encode only cache misses; return padded features and a valid-cue mask.

        No L2 normalization is applied. The cache stores only the frozen CLIP
        output, before the captioner's trainable Linear/LayerNorm projector.
        """
        groups = [[normalize_cue(cue) for cue in cues] for cues in cues_per_sample]
        if not groups or any(not cues for cues in groups):
            raise ValueError("Each sample must contain at least one cue.")
        if any(not cue for cues in groups for cue in cues):
            raise ValueError("Empty cue strings must be removed before CLIP encoding.")
        missing = list(dict.fromkeys(cue for cues in groups for cue in cues if cue not in self.cache))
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
                    self.cache[text] = embedding.clone()

        max_cues = max(map(len, groups))
        cue_features = torch.zeros(len(groups), max_cues, self.output_dim, dtype=torch.float32)
        cue_mask = torch.zeros(len(groups), max_cues, dtype=torch.bool)
        for index, cues in enumerate(groups):
            cue_features[index, :len(cues)] = torch.stack([self.cache[cue] for cue in cues])
            cue_mask[index, :len(cues)] = True
        cue_features = cue_features.to(self.device)
        cue_mask = cue_mask.to(self.device)

        return cue_features, cue_mask
