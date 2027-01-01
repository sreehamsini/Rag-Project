from typing import List, Dict, Any
import re
import os
import hashlib
import json
try:
    from diskcache import Cache
except ImportError:
    Cache = None

from .tfidf_retriever import TFIDFRetriever
from .hybrid_retriever import HybridRetriever
from .multi_query_retriever import MultiQueryRetriever
from ..utils.logger import logger
from ..rag_config import config

class RetrieverRouter:
    def __init__(self, mode: str = "tfidf", hybrid_alpha: float = 0.5):
        self.mode = mode
        self.hybrid_alpha = hybrid_alpha
        self.tfidf_retriever = TFIDFRetriever()
        self.transformer_retriever = None
        
        # Try to initialize TransformerRetriever
        try:
            from .transformer_retriever import TransformerRetriever
            self.transformer_retriever = TransformerRetriever()
        except Exception as e:
            logger.warning(f"Transformer retriever unavailable: {e}. Falling back to TF-IDF.")
            if self.mode in ["transformer", "hybrid", "auto"]:
                self.mode = "tfidf"

        self.hybrid_retriever = HybridRetriever(
            self.tfidf_retriever, 
            self.transformer_retriever, 
            alpha=hybrid_alpha
        ) if self.transformer_retriever else None
        
        self.last_selected_mode = None
        self.last_selection_reason = ""
        
        # Multi-Query state (will be initialized if LLM is available)
        self.multi_query_retriever = None
        
        # Initialize Cache
        cache_dir = os.path.join(config.PERSIST_DIR, "retrieval_cache")
        self.cache = Cache(cache_dir) if (Cache and getattr(config, 'RETRIEVAL_CACHE_ENABLED', True)) else None
        
        # Pre-build mapping for context expansion
        self._doc_id_map = {}
        self._last_doc_list_id = None
        self._last_doc_list_len = -1
        self._sync_doc_map()

    def _sync_doc_map(self):
        """Synchronizes the persistent document map with the current TF-IDF index."""
        all_docs = self.tfidf_retriever.documents if self.tfidf_retriever else []
        self._doc_id_map = {doc.get("chunk_id"): doc for doc in all_docs if doc.get("chunk_id")}
        self._last_doc_list_id = id(all_docs)
        self._last_doc_list_len = len(all_docs)

    def set_llm_client(self, llm_client):
        """Allows initializing Multi-Query expansion if an LLM is available."""
        if llm_client:
            self.multi_query_retriever = MultiQueryRetriever(self._basic_search, llm_client)

    def _get_query_hash(self, query: str, top_k: int, mode: str, filters: Dict = None) -> str:
        data = f"{query}_{top_k}_{mode}_{self.hybrid_alpha}_{json.dumps(filters or {}, sort_keys=True)}"
        return hashlib.sha256(data.encode()).hexdigest()

    def _apply_mmr(self, chunks: List[Dict[str, Any]], top_k: int, lambda_param: float = 0.7) -> List[Dict[str, Any]]:
        """
        Maximal Marginal Relevance (MMR) deduplication.
        Balances relevance score with candidate content diversity.
        """
        if len(chunks) <= top_k or top_k <= 0:
            return chunks[:top_k]

        def _text_sim(text1: str, text2: str) -> float:
            s1, s2 = set(text1.lower().split()), set(text2.lower().split())
            if not s1 or not s2: return 0.0
            return len(s1 & s2) / float(len(s1 | s2))

        selected = []
        candidates = list(chunks)

        while len(selected) < top_k and candidates:
            best_candidate = None
            best_mmr_score = -float('inf')

            for cand in candidates:
                rel_score = cand.get("score", 0.0)
                if not selected:
                    mmr_score = rel_score
                else:
                    max_sim = max(_text_sim(cand.get("text", ""), s.get("text", "")) for s in selected)
                    mmr_score = lambda_param * rel_score - (1.0 - lambda_param) * max_sim

                if mmr_score > best_mmr_score:
                    best_mmr_score = mmr_score
                    best_candidate = cand

            if best_candidate:
                selected.append(best_candidate)
                candidates.remove(best_candidate)
            else:
                break

        return selected

    def _calibrate_threshold(self, results: List[Dict[str, Any]], base_threshold: float = 0.1) -> List[Dict[str, Any]]:
        """
        Dynamically auto-calibrates score threshold using standard deviation and mean.
        """
        if not results:
            return []

        scores = [r.get("score", 0.0) for r in results]
        mean_score = sum(scores) / len(scores)
        variance = sum((s - mean_score) ** 2 for s in scores) / len(scores)
        std_dev = variance ** 0.5

        # Adaptive cutoff: mean - 0.5 * std_dev, bounded by base_threshold
        calibrated_cutoff = max(base_threshold, mean_score - 0.5 * std_dev)
        filtered = [r for r in results if r.get("score", 0.0) >= calibrated_cutoff]

        if not filtered and results:
            logger.info("Adaptive threshold: 0 candidates passed cutoff; falling back to top candidates.")
            filtered = results[:min(3, len(results))]

        return filtered

    def _expand_context_window(self, selected_chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Expands selected chunks by pulling adjacent context chunks from the same source document.
        Utilizes stable chunk_id (format: {source}_{chunk_index}) for deterministic matching.
        """
        all_docs = self.tfidf_retriever.documents if self.tfidf_retriever else []
        if not selected_chunks or not all_docs:
            return selected_chunks

        # Check for external mutations (e.g. from pipeline.py updating TF-IDF directly)
        if getattr(self, '_last_doc_list_id', None) != id(all_docs) or getattr(self, '_last_doc_list_len', -1) != len(all_docs):
            self._sync_doc_map()

        expanded = []
        seen_ids = set()

        for chunk in selected_chunks:
            cid = chunk.get("chunk_id")
            if cid and cid not in seen_ids:
                seen_ids.add(cid)
                expanded.append(chunk)

                # Deterministically locate adjacent chunk: {source}_{index + 1}
                try:
                    parts = cid.rsplit("_", 1)
                    if len(parts) == 2 and parts[1].isdigit():
                        source_prefix, idx_str = parts[0], parts[1]
                        next_cid = f"{source_prefix}_{int(idx_str) + 1}"
                        if next_cid in self._doc_id_map and next_cid not in seen_ids:
                            seen_ids.add(next_cid)
                            next_chunk = self._doc_id_map[next_cid].copy()
                            next_chunk["is_context_expansion"] = True
                            expanded.append(next_chunk)
                except Exception:
                    pass
            elif not cid:
                # Fallback for documents without explicit chunk_id
                src = chunk.get("source")
                c_text = chunk.get("text", "")
                text_key = (src, c_text[:60])
                if text_key not in seen_ids:
                    seen_ids.add(text_key)
                    expanded.append(chunk)

        return expanded

    def fit(self, chunks: List[Dict[str, Any]]):
        if self.mode == "auto" or self.mode == "hybrid":
            self.tfidf_retriever.fit(chunks)
            if self.transformer_retriever:
                self.transformer_retriever.fit(chunks)
        elif self.mode == "tfidf":
            self.tfidf_retriever.fit(chunks)
        elif self.mode == "transformer" and self.transformer_retriever:
            self.transformer_retriever.fit(chunks)
        
        self._sync_doc_map()
        
        if self.cache:
            self.cache.clear()

    def list_documents(self) -> List[Dict[str, Any]]:
        """Returns a list of unique documents with metadata."""
        docs = self.tfidf_retriever.documents if self.tfidf_retriever else []
        if not docs and self.transformer_retriever and self.transformer_retriever.vector_store:
            docs = self.transformer_retriever.vector_store.documents
            
        unique_docs = {}
        for d in docs:
            src = d.get("source", "Unknown")
            if src not in unique_docs:
                unique_docs[src] = {
                    "source": src,
                    "filename": os.path.basename(src),
                    "chunk_count": 0,
                    "metadata": d.get("metadata", {})
                }
            unique_docs[src]["chunk_count"] += 1
            
        return list(unique_docs.values())

    def _apply_filters(self, chunks: List[Dict[str, Any]], filters: Dict[str, Any]) -> List[Dict[str, Any]]:
        if not filters:
            return chunks
            
        filtered = []
        for c in chunks:
            match = True
            for key, val in filters.items():
                if not val: continue
                # Case-insensitive partial match for source/filename
                if key == "source":
                    if val.lower() not in c.get("source", "").lower():
                        match = False
                        break
                elif key in c:
                    if str(val).lower() not in str(c[key]).lower():
                        match = False
                        break
                elif "metadata" in c and key in c["metadata"]:
                    if str(val).lower() not in str(c["metadata"][key]).lower():
                        match = False
                        break
                else:
                    pass 
            if match:
                filtered.append(c)
        return filtered

    def _classify_query(self, query: str) -> str:
        if not self.transformer_retriever:
            return "tfidf"
            
        query_lower = query.lower()
        if re.search(r'["\'].*?["\']', query) or len(query.split()) < 3:
            self.last_selection_reason = "Keyword focus (Short/Quoted query)"
            return "tfidf"
        if any(w in query_lower for w in ["explain", "why", "how", "summarize", "context"]):
            self.last_selection_reason = "Reasoning focus (Hybrid engine)"
            return "hybrid"
        if any(w in query_lower for w in ["who", "what", "where", "list"]):
             self.last_selection_reason = "Fact focus (Semantic engine)"
             return "transformer"
        return "hybrid"

    def search(self, query: str, top_k: int = 5, filters: Dict = None, intent: str = "SEARCH") -> List[Dict[str, Any]]:
        if intent == "METADATA_QUERY":
            all_docs = self.list_documents()
            filtered_docs = all_docs
            if filters:
                for k, v in filters.items():
                    filtered_docs = [d for d in filtered_docs if v.lower() in str(d.get(k, "")).lower() or v.lower() in str(d.get("metadata", {}).get(k, "")).lower()]
            
            count = len(filtered_docs)
            filter_desc = f" with {filters}" if filters else ""
            return [{
                "text": f"Metadata Insight: There are {count} documents matching your request{filter_desc}.",
                "source": "System Metadata",
                "score": 1.0,
                "metadata": {"count": count, "filters": filters}
            }]

        if intent in ["DOC_SEARCH", "DOCUMENT_LOOKUP"]:
            all_docs = self.list_documents()
            if query:
                 match = re.search(r'#?(\d+)', query)
                 if match:
                     try:
                         doc_idx = int(match.group(1)) - 1
                         if 0 <= doc_idx < len(all_docs):
                             d = all_docs[doc_idx]
                             return [{"text": f"Document Found: {d['filename']}\nLocation: {d['source']}\nInformation: This document contains {d['chunk_count']} segments of knowledge.", "source": d['source'], "metadata": d}]
                     except Exception:
                         pass

            if query and query.strip() and len(query) > 2:
                results = [d for d in all_docs if query.lower() in d['filename'].lower() or query.lower() in d['source'].lower()]
                if results:
                    return [{"text": f"Found Match: {d['filename']}", "source": d['source'], "metadata": d} for d in results]
            
            return [{"text": f"Available Knowledge: {d['filename']}", "source": d['source'], "metadata": d} for d in all_docs]

        is_factual = intent in ["SEARCH", "QA", "SUMMARY", "SUMMARIZATION", "ANALYSIS", "COMPARISON", "TRANSLATION", "DOCUMENT_LOOKUP"]
        if self.multi_query_retriever and is_factual:
            try:
                return self.multi_query_retriever.search(query, top_k, filters=filters)
            except Exception as e:
                logger.warning(f"Multi-Query expansion failed: {e}. Falling back to basic search.")
                return self._basic_search(query, top_k, filters=filters)
        
        return self._basic_search(query, top_k, filters=filters)

    def _basic_search(self, query: str, top_k: int = 5, filters: Dict = None) -> List[Dict[str, Any]]:
        active_mode = self.mode
        if self.mode == "auto":
            active_mode = self._classify_query(query)
            self.last_selected_mode = active_mode
        else:
            self.last_selected_mode = self.mode
            self.last_selection_reason = f"Manual: {self.mode}"

        if not self.transformer_retriever and active_mode in ["transformer", "hybrid"]:
            active_mode = "tfidf"
            self.last_selected_mode = "tfidf"
            self.last_selection_reason = "Fallback: Transformer unavailable"

        if self.cache:
            q_hash = self._get_query_hash(query, top_k, active_mode, filters)
            cached_results = self.cache.get(q_hash)
            if cached_results is not None:
                logger.debug(f"Retrieval cache hit: mode={active_mode}, count={len(cached_results)}")
                return cached_results

        results = []
        try:
            # Over-retrieve candidates for MMR and adaptive thresholding
            pool_k = max(top_k * 3, 10)
            if active_mode == "tfidf":
                results = self.tfidf_retriever.search(query, pool_k)
            elif active_mode == "transformer" and self.transformer_retriever:
                results = self.transformer_retriever.search(query, pool_k)
            elif active_mode == "hybrid" and self.hybrid_retriever:
                self.hybrid_retriever.alpha = self.hybrid_alpha
                results = self.hybrid_retriever.search(query, pool_k)
            else:
                results = self.tfidf_retriever.search(query, pool_k)
        except Exception as e:
            logger.error(f"Basic search failed for mode={active_mode}: {e}")
            raise e
            
        if filters:
            results = self._apply_filters(results, filters)

        # 1. MMR Deduplication
        results = self._apply_mmr(results, top_k=top_k * 2)

        # 2. Adaptive Threshold Calibration
        results = self._calibrate_threshold(results)

        # 3. Context Window Expansion
        results = self._expand_context_window(results)
        results = results[:max(top_k * 2, top_k)]

        if self.cache:
            q_hash = self._get_query_hash(query, top_k, active_mode, filters)
            self.cache.set(q_hash, results)
        logger.info(f"Retrieval complete: mode={active_mode}, count={len(results)}, filters={filters}")
        return results

    def get_last_selection_info(self) -> Dict[str, str]:
        return {"selected_mode": self.last_selected_mode, "reason": self.last_selection_reason}

    def save(self, path: str):
        os.makedirs(path, exist_ok=True)
        if self.mode in ["hybrid", "auto"]:
            self.tfidf_retriever.save(os.path.join(path, "tfidf.pkl"))
            if self.transformer_retriever:
                self.transformer_retriever.save(os.path.join(path, "transformer", "faiss_index"))
        elif self.mode == "tfidf":
            self.tfidf_retriever.save(os.path.join(path, "tfidf.pkl"))
        elif self.mode == "transformer" and self.transformer_retriever:
            self.transformer_retriever.save(os.path.join(path, "transformer", "faiss_index"))

    def load(self, path: str) -> bool:
        if not os.path.exists(path):
            logger.warning(f"Index base path does not exist: {path}")
            return False
            
        logger.info(f"RetrieverRouter: Loading index from {path} (mode={self.mode})")
        
        t1 = self.tfidf_retriever.load(os.path.join(path, "tfidf.pkl"))
        logger.info(f"- TF-IDF load status: {t1} (Chunks: {len(self.tfidf_retriever.documents) if t1 else 0})")
        
        t2 = False
        if self.transformer_retriever:
            t2 = self.transformer_retriever.load(os.path.join(path, "transformer", "faiss_index"))
            count = len(self.transformer_retriever.vector_store.documents) if (t2 and self.transformer_retriever.vector_store) else 0
            logger.info(f"- Transformer load status: {t2} (Vectors: {count})")
        else:
            logger.info("- Transformer retriever not initialized, skipping load.")

        if self.mode == "tfidf":
            return t1
        if self.mode == "transformer":
            if not t2:
                logger.error("RetrieverRouter: Transformer requested but failed to load.")
            return t2
        
        # For hybrid/auto, we require BOTH if transformer is initialized.
        # This prevents silently running in a degraded state.
        if (self.mode == "hybrid" or self.mode == "auto") and self.transformer_retriever:
            if not (t1 and t2):
                logger.error(f"RetrieverRouter: Load failed for one or more components in {self.mode} mode.")
            success = t1 and t2
        else:
            success = t1 or t2
            
        if success:
            self._sync_doc_map()
            
        return success
