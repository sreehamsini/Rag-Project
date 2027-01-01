import os
import hashlib
import numpy as np
from typing import List, Dict, Any, Optional
from .transformer_embedder import TransformerEmbedder
from ..rag_config import config

try:
    import joblib
    joblib_available = True
except ImportError:
    joblib_available = False

def compute_text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()

class EmbeddingRouter:
    def __init__(self, model_name: str = None, batch_size: int = 32, cache_dir: str = None):
        self.embedder = TransformerEmbedder(model_name, batch_size=batch_size)
        self.model_name = self.embedder.model_name
        self.batch_size = batch_size
        self.dimension = getattr(self.embedder, 'dimension', 1536)

        # 4.1 Disk Cache directory setup
        self.cache_dir = cache_dir or os.path.join(os.path.dirname(__file__), "..", "..", "cache", "embeddings")
        os.makedirs(self.cache_dir, exist_ok=True)
        self.cache_file = os.path.join(self.cache_dir, f"{compute_text_sha256(self.model_name)[:12]}_cache.joblib")
        self.memory_cache = self._load_disk_cache()

    @property
    def is_available(self) -> bool:
        return getattr(self.embedder, 'is_available', False)

    def _load_disk_cache(self) -> Dict[str, List[float]]:
        if joblib_available and os.path.exists(self.cache_file):
            try:
                return joblib.load(self.cache_file)
            except Exception:
                return {}
        return {}

    def _save_disk_cache(self):
        if joblib_available and self.memory_cache:
            try:
                joblib.dump(self.memory_cache, self.cache_file)
            except Exception as e:
                print(f"Warning: Failed to save embedding cache: {e}")

    def embed_documents(self, texts: List[str], batch_size: int = None) -> np.ndarray:
        """
        Embeds documents with SHA-256 disk caching (4.1) and batched processing (4.2).
        """
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        bs = batch_size or self.batch_size

        # 4.3 BGE passage instruction if applicable
        passage_prefix = ""
        if "bge" in self.model_name.lower():
            passage_prefix = "" # Passage usually un-prefixed in BGE v1.5 unless requested

        cached_embeddings = []
        missing_texts = []
        missing_indices = []

        for idx, t in enumerate(texts):
            formatted_text = f"{passage_prefix}{t}" if passage_prefix else t
            t_hash = compute_text_sha256(formatted_text)
            
            if t_hash in self.memory_cache:
                cached_embeddings.append((idx, self.memory_cache[t_hash]))
            else:
                missing_texts.append(formatted_text)
                missing_indices.append((idx, t_hash))

        if missing_texts:
            new_embeds = self.embedder.embed(missing_texts, batch_size=bs)
            for (orig_idx, t_hash), emb in zip(missing_indices, new_embeds):
                self.memory_cache[t_hash] = emb
                cached_embeddings.append((orig_idx, emb))
            self._save_disk_cache()

        # Sort back to original input order
        cached_embeddings.sort(key=lambda x: x[0])
        result = [emb for _, emb in cached_embeddings]
        return np.array(result, dtype=np.float32)

    def embed_query(self, text: str, query_instruction: str = None) -> np.ndarray:
        """
        Embeds search query with BGE instruction prefix support (4.3).
        """
        if not text:
            return np.zeros((1, self.dimension), dtype=np.float32)

        # 4.3 BGE query instruction prefix
        if query_instruction is not None:
            prefix = query_instruction
        elif "bge" in self.model_name.lower():
            prefix = "Represent this sentence for searching relevant passages: "
        else:
            prefix = ""

        query_text = f"{prefix}{text}" if prefix else text
        t_hash = compute_text_sha256(query_text)

        if t_hash in self.memory_cache:
            return np.array([self.memory_cache[t_hash]], dtype=np.float32)

        emb = self.embedder.embed([query_text], batch_size=1)[0]
        self.memory_cache[t_hash] = emb
        self._save_disk_cache()
        return np.array([emb], dtype=np.float32)
