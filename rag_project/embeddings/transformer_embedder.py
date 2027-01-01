from typing import List, Optional

import requests

from ..llm.api_client import (
    OPENAI_COMPATIBLE_PROVIDERS,
    create_gemini_sdk_client,
    create_openai_sdk_client,
    detect_provider_from_key,
    resolve_capability_config,
)
from ..rag_config import config
from ..utils.logger import logger

DEFAULT_EMBEDDING_DIMENSIONS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
    "gemini-embedding-001": 3072,
    "text-embedding-004": 768,
    "mistral-embed": 1024,
    "BAAI/bge-base-en-v1.5": 768,
    "BAAI/bge-small-en-v1.5": 384,
}


class TransformerEmbedder:
    """Embedding generator backed by any configured embedding-capable API provider."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        batch_size: int = 32,
        api_key: Optional[str] = None,
        provider: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        self.batch_size = batch_size
        self.api_key = api_key
        self.provider = provider
        self.base_url = base_url
        self.raw_model_name = None
        self.model_name = "unconfigured"
        self.dimension = getattr(config, "OPENAI_EMBEDDING_DIMENSIONS", 1536)
        self.client = None
        self._init_provider(model_name)

    def _init_provider(self, explicit_model: Optional[str]):
        if self.api_key:
            prov = (self.provider or detect_provider_from_key(self.api_key, self.base_url)).lower()
            raw_model = explicit_model or "text-embedding-3-small"
            self.provider = prov
            self.raw_model_name = raw_model
            self.model_name = f"{prov}:{raw_model}"
            self.dimension = DEFAULT_EMBEDDING_DIMENSIONS.get(raw_model, self.dimension)
            self.client = self._build_client(prov, self.api_key, self.base_url)
            return

        emb_cfg = resolve_capability_config("embeddings")
        if not emb_cfg or not emb_cfg.embedding_model:
            return

        self.provider = emb_cfg.provider
        if explicit_model:
            raw_model = explicit_model.split(":", 1)[1] if explicit_model.startswith(f"{emb_cfg.provider}:") else explicit_model
        else:
            raw_model = emb_cfg.embedding_model

        self.raw_model_name = raw_model
        self.model_name = f"{emb_cfg.provider}:{raw_model}"
        self.dimension = DEFAULT_EMBEDDING_DIMENSIONS.get(raw_model, emb_cfg.embedding_dim or 1536)
        self.api_key = emb_cfg.api_key
        self.base_url = emb_cfg.base_url
        self.client = self._build_client(emb_cfg.provider, emb_cfg.api_key, emb_cfg.base_url)

    def _build_client(self, provider: str, api_key: str, base_url: Optional[str]):
        if provider == "gemini":
            return create_gemini_sdk_client(api_key)
        if provider == "huggingface":
            return api_key
        if provider in OPENAI_COMPATIBLE_PROVIDERS:
            return create_openai_sdk_client(api_key, base_url=base_url)
        return None

    @property
    def is_available(self) -> bool:
        return self.client is not None and bool(self.raw_model_name)

    def _embed_gemini_batch(self, batch: List[str]) -> List[List[float]]:
        response = self.client.models.embed_content(
            model=self.raw_model_name,
            contents=batch,
        )
        return [list(item.values) for item in response.embeddings]

    def _embed_hf_batch(self, batch: List[str]) -> List[List[float]]:
        hf_base = getattr(config, "HF_INFERENCE_BASE_URL", "https://router.huggingface.co/hf-inference/models").rstrip("/")
        url = f"{hf_base}/{self.raw_model_name}/pipeline/feature-extraction"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        resp = requests.post(
            url,
            headers=headers,
            json={"inputs": batch},
            timeout=getattr(config, "LLM_TIMEOUT", 120),
        )
        resp.raise_for_status()
        data = resp.json()
        vectors: List[List[float]] = []
        for row in data:
            if row and isinstance(row[0], list):
                dim = len(row[0])
                mean_vec = [sum(tok[i] for tok in row) / len(row) for i in range(dim)]
                vectors.append(mean_vec)
            else:
                vectors.append([float(v) for v in row])
        return vectors

    def _embed_openai_batch(self, batch: List[str]) -> List[List[float]]:
        response = self.client.embeddings.create(
            model=self.raw_model_name,
            input=batch,
        )
        sorted_data = sorted(response.data, key=lambda item: item.index)
        return [list(item.embedding) for item in sorted_data]

    def embed(self, texts: List[str], batch_size: Optional[int] = None) -> List[List[float]]:
        if not texts:
            return []

        if not self.is_available:
            raise RuntimeError("Embeddings unavailable: no embedding-capable API key is configured.")

        max_batch = 100 if self.provider == "gemini" else 2048
        bs = min(batch_size or self.batch_size, max_batch)
        cleaned_texts = [t[:30000] if (t and t.strip()) else " " for t in texts]

        all_embeddings: List[List[float]] = []
        try:
            for start in range(0, len(cleaned_texts), bs):
                batch = cleaned_texts[start:start + bs]
                if self.provider == "gemini":
                    all_embeddings.extend(self._embed_gemini_batch(batch))
                elif self.provider == "huggingface":
                    all_embeddings.extend(self._embed_hf_batch(batch))
                else:
                    all_embeddings.extend(self._embed_openai_batch(batch))

            if all_embeddings:
                self.dimension = len(all_embeddings[0])
        except Exception as e:
            logger.error(f"Embedding request failed for {self.model_name}: {e}")
            raise

        return all_embeddings
