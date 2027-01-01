import numpy as np
import pickle
import os
from typing import List, Dict, Any
from .bm25_retriever import BM25Retriever

class TFIDFRetriever:
    """
    Retriever alias wrapping BM25Okapi ranking for backward compatibility.
    Replaces classic TF-IDF cosine similarity with BM25Okapi.
    """
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.bm25_retriever = BM25Retriever(k1=k1, b=b)

    @property
    def documents(self) -> List[Dict[str, Any]]:
        return self.bm25_retriever.documents

    @documents.setter
    def documents(self, docs: List[Dict[str, Any]]):
        self.bm25_retriever.documents = docs

    def fit(self, documents: List[Dict[str, Any]]):
        """Fits the BM25 retriever on the provided documents."""
        self.bm25_retriever.fit(documents)

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Searches for top_k relevant documents using BM25Okapi."""
        return self.bm25_retriever.search(query, top_k=top_k)

    def clear(self):
        self.bm25_retriever.clear()

    def save(self, path: str):
        """Saves the BM25 index and documents to a file."""
        self.bm25_retriever.save(path)

    def load(self, path: str) -> bool:
        """Loads the BM25 index and documents from a file."""
        # Try loading BM25 index first
        if self.bm25_retriever.load(path):
            return True
        
        # Fallback to legacy TF-IDF pkl if path exists
        if os.path.exists(path):
            try:
                with open(path, 'rb') as f:
                    data = pickle.load(f)
                    docs = data.get("documents", [])
                    if docs:
                        self.fit(docs)
                        return True
            except Exception as e:
                print(f"Error loading legacy index: {e}")
                return False
        return False

