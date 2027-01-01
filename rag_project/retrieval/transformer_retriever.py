from typing import List, Dict
import os
from ..utils.logger import logger

if __package__ and __package__.startswith("rag_project."):
    from ..embeddings.embedding_router import EmbeddingRouter
    from ..vectordb.faiss_store import FAISSStore
else:
    from embeddings.embedding_router import EmbeddingRouter
    from vectordb.faiss_store import FAISSStore

class TransformerRetriever:
    def __init__(self, model_type: str = None):
        """
        Initializes the Transformer-based retriever.
        """
        self.embeddings_model = EmbeddingRouter(model_type)
        if not self.embeddings_model.is_available:
            raise RuntimeError("API embeddings unavailable: no embedding-capable API key is configured.")
        self.vector_store = FAISSStore()

    def fit(self, documents: List[Dict]):
        """
        Generates embeddings only for NEW documents and adds them to the index.
        """
        if not documents:
            logger.info("TransformerRetriever: No documents provided to fit.")
            return
            
        # 1. Filter out documents already in the store if any
        existing_texts = {d['text']: 1 for d in (self.vector_store.documents if self.vector_store else [])}
        new_docs = [d for d in documents if d['text'] not in existing_texts]
        
        logger.info(f"TransformerRetriever: Total documents={len(documents)}, New unique={len(new_docs)}")
        
        if not new_docs:
            logger.info("TransformerRetriever: No new unique chunks to embed.")
            return

        texts = [doc['text'] for doc in new_docs]
        logger.info(f"TransformerRetriever: Generating embeddings for {len(texts)} NEW chunks using {self.embeddings_model.model_name}...")
        
        embeddings = self.embeddings_model.embed_documents(texts)
        logger.info(f"TransformerRetriever: Generated Embeddings shape={embeddings.shape}")
        
        if embeddings.size == 0:
            logger.error("TransformerRetriever: CRITICAL - Generated embeddings array is empty!")
            raise ValueError("Failed to generate embeddings: resulting array is empty.")
        
        # 4.4 Dimension validation on model vs stored index
        model_dim = embeddings.shape[1]
        if self.vector_store is not None and self.vector_store.dimension is not None:
            if self.vector_store.dimension != model_dim:
                err_msg = f"Embedding dimension mismatch: model '{self.embeddings_model.model_name}' generates dimension {model_dim}, but vector store index dimension is {self.vector_store.dimension}."
                logger.error(err_msg)
                raise ValueError(err_msg)

        if self.vector_store is None:
            self.vector_store = FAISSStore(model_dim, use_hnsw=(len(texts) > 500))
        elif self.vector_store.dimension is None:
            self.vector_store.dimension = model_dim
            self.vector_store._init_index()
            
        old_count = len(self.vector_store.documents)
        self.vector_store.add_documents(embeddings, new_docs)
        new_count = len(self.vector_store.documents)
        
        logger.info(f"TransformerRetriever: FAISS vectors before={old_count}, added={len(new_docs)}, total after={new_count}")
        
        if new_count == 0:
            logger.error("TransformerRetriever: CRITICAL - FAISS index is empty after fit!")
            raise RuntimeError("FAISS index failed to populate.")

    def clear(self):
        """Resets the vector store."""
        if self.vector_store:
            self.vector_store.clear()

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Performs semantic search using transformer embeddings.
        """
        if not self.vector_store or self.vector_store.index is None:
            logger.warning("TransformerRetriever: Vector store or index is missing.")
            return []
            
        query_embedding = self.embeddings_model.embed_query(query)
        
        # Detailed Debug Logs
        logger.debug(f"Transformer Search - Query: {query!r}")
        logger.debug(f"Transformer Search - Embedding Shape: {query_embedding.shape}")
        logger.debug(f"Transformer Search - Index Dimension: {self.vector_store.dimension}")
        logger.debug(f"Transformer Search - Index Vector Count: {len(self.vector_store.documents)}")
        
        results = self.vector_store.search(query_embedding, top_k)
        
        logger.debug(f"Transformer Search - Results: {len(results)}")
        if results:
            logger.debug(f"Transformer Search - Top Score: {results[0].get('score'):.4f}")
        else:
            logger.warning(f"Transformer Search - Returned 0 results for query: {query!r}")
            
        return results

    def save(self, path: str):
        if self.vector_store:
            self.vector_store.save(path)

    def load(self, path: str) -> bool:
        # We need to know the dimension to initialize, but load() handles it.
        if not self.vector_store:
            self.vector_store = FAISSStore()
        return self.vector_store.load(path)
