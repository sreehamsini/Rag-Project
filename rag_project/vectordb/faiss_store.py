import numpy as np
import os
import json
from typing import List, Dict, Optional
from ..utils.logger import logger
from .metadata_store import DocStore

class FAISSStore:
    def __init__(self, dimension: int = None, use_hnsw: bool = False):
        self.dimension = dimension
        self.use_hnsw = use_hnsw
        self.index = None
        self.documents = []
        self._id_map = {}
        self.next_vector_id = 0
        self._doc_store = DocStore()
        self._faiss_available = None
        
        if dimension is not None:
            self._init_index()

    def _check_faiss(self) -> bool:
        if self._faiss_available is None:
            try:
                import faiss
                self._faiss_available = True
            except ImportError:
                self._faiss_available = False
        return self._faiss_available

    def _init_index(self):
        if not self._check_faiss():
            raise ImportError("faiss-cpu or faiss-gpu is not installed. Semantic search will be unavailable.")
        import faiss
            
        if self.use_hnsw:
            # Using Inner Product with normalization for Cosine Similarity wrapped in IndexIDMap2 for deletions
            base_index = faiss.IndexHNSWFlat(self.dimension, 32, faiss.METRIC_INNER_PRODUCT)
            base_index.hnsw.efConstruction = 40
            base_index.hnsw.efSearch = 16
            self.index = faiss.IndexIDMap2(base_index)
            logger.info(f"FAISS: Initialized HNSW IndexIDMap2 with dimension {self.dimension}")
        else:
            base_index = faiss.IndexFlatIP(self.dimension)
            self.index = faiss.IndexIDMap2(base_index)
            logger.info(f"FAISS: Initialized Flat IP IndexIDMap2 with dimension {self.dimension}")

    def add_documents(self, embeddings: np.ndarray, documents: List[Dict]):
        if self.dimension is None:
            self.dimension = embeddings.shape[1]
            self._init_index()
            
        if embeddings.shape[1] != self.dimension:
            raise ValueError(f"Embedding dimension mismatch. Expected {self.dimension}, got {embeddings.shape[1]}")
            
        if self.index is None:
             self._init_index()
             
        import faiss
        # Normalize for Cosine Similarity
        embeddings_copy = embeddings.astype('float32')
        faiss.normalize_L2(embeddings_copy)
        
        old_total = self.index.ntotal
        start_id = self.next_vector_id
        count = len(documents)
        ids = np.arange(start_id, start_id + count, dtype=np.int64)
        self.next_vector_id += count

        # Assign explicit vector_id to each document dictionary for metadata mapping
        new_docs = []
        for idx, doc in enumerate(documents):
            d_copy = doc.copy()
            vector_id = int(ids[idx])
            d_copy["vector_id"] = vector_id
            
            # Phase 5: Extract and store parent_text in DocStore
            parent_id = d_copy.get("parent_id") or d_copy.get("metadata", {}).get("parent_id")
            parent_text = d_copy.pop("parent_text", None)
            
            if "metadata" in d_copy and "parent_text" in d_copy["metadata"]:
                if parent_text is None:
                    parent_text = d_copy["metadata"]["parent_text"]
                del d_copy["metadata"]["parent_text"]
                
            if parent_id and parent_text:
                self._doc_store.put(parent_id, parent_text)
                
            new_docs.append(d_copy)
            self._id_map[vector_id] = d_copy
        
        self.index.add_with_ids(embeddings_copy, ids)
        self.documents.extend(new_docs)
        new_total = self.index.ntotal
        
        logger.info(f"FAISS: Added {len(documents)} vectors with IDs {start_id}..{start_id + count - 1}. Count: {old_total} -> {new_total}")

    def remove_documents_by_source(self, source_path: str) -> int:
        """Removes all vectors and metadata associated with a source document using vector_id."""
        if self.index is None or not self.documents:
            return 0
            
        ids_to_remove = []
        remaining_docs = []
        
        for doc in self.documents:
            if doc.get("source") == source_path:
                if "vector_id" in doc:
                    ids_to_remove.append(doc["vector_id"])
                    self._id_map.pop(doc["vector_id"], None)
            else:
                remaining_docs.append(doc)
                
        if ids_to_remove:
            import faiss
            id_array = np.array(ids_to_remove, dtype=np.int64)
            id_selector = faiss.IDSelectorArray(id_array)
            self.index.remove_ids(id_selector)
            self.documents = remaining_docs
            logger.info(f"FAISS: Removed {len(ids_to_remove)} vectors for source '{source_path}'")
            
        return len(ids_to_remove)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Dict]:
        if self.index is None:
            return []
            
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
            
        if query_embedding.shape[1] != self.dimension:
            raise ValueError(f"Query embedding dimension mismatch. Index has {self.dimension}, query has {query_embedding.shape[1]}")

        import faiss
        # Normalize for Cosine Similarity
        query_copy = query_embedding.astype('float32')
        faiss.normalize_L2(query_copy)
            
        distances, indices = self.index.search(query_copy, top_k)
        
        results = []
        for i, idx in enumerate(indices[0]):
            if idx != -1:
                # Look up document by vector_id (or index fallback for legacy metadata)
                doc = self._id_map.get(int(idx))
                if doc is None and 0 <= idx < len(self.documents):
                    doc = self.documents[int(idx)]
                if doc:
                    d_res = doc.copy()
                    d_res['score'] = float(distances[0][i])
                    
                    # Phase 5: Restore parent_text from DocStore
                    parent_id = d_res.get("parent_id") or d_res.get("metadata", {}).get("parent_id")
                    if parent_id:
                        p_text = self._doc_store.get(parent_id)
                        if p_text is not None:
                            d_res["parent_text"] = p_text
                            # Make a fresh copy of metadata to avoid modifying the cached _id_map dict
                            if "metadata" in d_res:
                                d_res["metadata"] = d_res["metadata"].copy()
                                d_res["metadata"]["parent_text"] = p_text
                                
                    results.append(d_res)
        return results

    def save(self, path: str):
        """Saves the index and metadata to disk using atomic writes for metadata."""
        if not self._check_faiss(): return
        import faiss
        
        if self.index is None:
            logger.warning(f"FAISS: Attempted to save empty/uninitialized index to {path}")
            return

        folder = os.path.dirname(path)
        if folder: os.makedirs(folder, exist_ok=True)
        
        index_path = f"{path}.index"
        meta_path = f"{path}.json"
        temp_meta_path = f"{path}.json.tmp"
        
        logger.info(f"FAISS: Saving index to {index_path} ({self.index.ntotal} vectors)")
        faiss.write_index(self.index, index_path)
        
        logger.info(f"FAISS: Saving metadata to {meta_path} ({len(self.documents)} documents) via atomic write")
        try:
            with open(temp_meta_path, 'w', encoding='utf-8') as f:
                json.dump(self.documents, f, ensure_ascii=False, separators=(",", ":"))
            
            if os.path.exists(meta_path):
                os.remove(meta_path)
            os.rename(temp_meta_path, meta_path)
            logger.info("FAISS: Metadata saved successfully.")
            
            # Phase 5: Save DocStore
            doc_store_path = f"{path}_doc_store.json"
            self._doc_store.save(doc_store_path)

        except Exception as e:
            logger.error(f"FAISS: Failed to save metadata to {meta_path}: {e}")
            if os.path.exists(temp_meta_path):
                os.remove(temp_meta_path)
            raise e

    def load(self, path: str) -> bool:
        """Loads the index and metadata from disk."""
        if not self._check_faiss(): return False
        import faiss
        
        index_path = f"{path}.index"
        meta_path = f"{path}.json"
        
        if os.path.exists(index_path) and os.path.exists(meta_path):
            try:
                try:
                    self.index = faiss.read_index(index_path)
                    
                    # Phase 12-A Migration: Check if loaded index is a legacy HNSW index
                    # faiss.read_index returns an IndexIDMap2 wrapping the inner index
                    # We can check the type of the wrapped index safely
                    if hasattr(self.index, 'index'):
                        inner_index = faiss.downcast_index(self.index.index)
                        if 'HNSW' in type(inner_index).__name__:
                            logger.warning("FAISS: Detected legacy HNSW index. Forcing safe rebuild for deletable architecture.")
                            return False
                        
                    self.dimension = self.index.d
                except Exception as fe:
                    logger.error(f"FAISS: Failed to read binary index file {index_path}: {fe}")
                    raise fe

                try:
                    with open(meta_path, 'r', encoding='utf-8') as f:
                        self.documents = json.load(f)
                    
                    self._id_map = {doc["vector_id"]: doc for doc in self.documents if "vector_id" in doc}
                    
                    # Restore next_vector_id from existing vector_ids
                    max_id = max([d.get("vector_id", -1) for d in self.documents], default=-1)
                    self.next_vector_id = max_id + 1
                    
                    # Phase 5: Load DocStore
                    doc_store_path = f"{path}_doc_store.json"
                    self._doc_store.load(doc_store_path)
                except Exception as je:
                    logger.error(f"FAISS: Failed to parse metadata JSON file {meta_path}: {je}")
                    raise je

                logger.info(f"FAISS: Successfully loaded index from {index_path} ({self.index.ntotal} vectors, next_vector_id={self.next_vector_id})")
                return True
            except Exception:
                self.index = None
                self.documents = []
                self._id_map = {}
                self.next_vector_id = 0
                return False
        
        logger.warning(f"FAISS: Index files missing at {path}")
        return False
        
        logger.warning(f"FAISS: Index files missing at {path}")
        return False

    def clear(self):
        logger.info("FAISS: Clearing index and documents.")
        self.index = None
        self.documents = []
        self._id_map = {}
        self._doc_store.clear()
        if self.dimension:
            self._init_index()
