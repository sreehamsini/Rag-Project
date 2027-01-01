from typing import List, Dict, Any
import numpy as np
from .tfidf_retriever import TFIDFRetriever
from .transformer_retriever import TransformerRetriever
from ..base import BaseRetriever
from ..utils.logger import logger

class HybridRetriever(BaseRetriever):
    def __init__(self, tfidf_retriever: TFIDFRetriever, transformer_retriever: TransformerRetriever, alpha: float = 0.5, k: int = 60):
        self.tfidf_retriever = tfidf_retriever
        self.transformer_retriever = transformer_retriever
        self.alpha = alpha # Weight for transformer (dense) - not strictly used in standard RRF but kept for compatibility
        self.k = k # RRF constant

    def fit(self, chunks: List[Dict[str, Any]]):
        self.tfidf_retriever.fit(chunks)
        if self.transformer_retriever:
            self.transformer_retriever.fit(chunks)

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        # Retrieve more than top_k to have a better pool for RRF
        retrieve_k = top_k * 5
        
        tfidf_results = self.tfidf_retriever.search(query, top_k=retrieve_k)
        transformer_results = []
        if self.transformer_retriever:
             transformer_results = self.transformer_retriever.search(query, top_k=retrieve_k)
        
        # Bug 11: Clearer logging
        logger.info(
            f"Hybrid retrieval components: TF-IDF={len(tfidf_results)}, "
            f"Transformer={len(transformer_results)}"
        )
        
        if not tfidf_results and not transformer_results:
            logger.warning(f"Hybrid retrieval returned 0 results for query: {query!r}")
            return []
        
        # RRF logic with alpha weighting
        rrf_scores = {} # map chunk_id to rrf_score
        chunk_map = {} # map chunk_id to chunk object
        
        # Helper to get unique ID
        def get_id(res):
            return res.get('chunk_id') or str(hash(res['text']))

        weight_sparse = 1.0 - self.alpha
        weight_dense = self.alpha

        # Process BM25/Sparse ranks
        for rank, res in enumerate(tfidf_results):
            cid = get_id(res)
            chunk_map[cid] = res
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + weight_sparse * (1.0 / (self.k + rank + 1))
            res['retrieval_score_tfidf'] = res.get('score', 0.0)
            
        # Process Transformer/Dense ranks
        for rank, res in enumerate(transformer_results):
            cid = get_id(res)
            if cid not in chunk_map:
                chunk_map[cid] = res
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + weight_dense * (1.0 / (self.k + rank + 1))
            res['retrieval_score_transformer'] = res.get('score', 0.0)
            
        # Convert to list and sort
        final_list = []
        max_rrf = max(rrf_scores.values()) if rrf_scores else 1.0
        for cid, score in rrf_scores.items():
            chunk = chunk_map[cid].copy()
            norm_score = float(score / max_rrf) if max_rrf > 0 else float(score)
            chunk["retrieval_score"] = score
            chunk["score"] = norm_score
            chunk["retrieval_metadata"] = {
                "rrf_score": score,
                "norm_score": norm_score,
                "method": "hybrid_rrf",
                "in_bm25": any(get_id(r) == cid for r in tfidf_results),
                "in_transformer": any(get_id(r) == cid for r in transformer_results)
            }
            final_list.append(chunk)
            
        final_list.sort(key=lambda x: x["score"], reverse=True)
        return final_list[:top_k]
