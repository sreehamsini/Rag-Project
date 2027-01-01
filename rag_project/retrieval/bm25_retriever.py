import math
import os
import pickle
import re
from typing import List, Dict, Any, Optional

def _tokenize(text: str) -> List[str]:
    """Simple tokenizer: lowercase, strip non-alphanumeric, split by whitespace."""
    if not text:
        return []
    words = re.findall(r'\w+', text.lower())
    return words

class BM25Okapi:
    """
    Pure-Python BM25Okapi ranking algorithm.
    Follows rank_bm25 implementation specification with zero external dependencies.
    """
    def __init__(self, k1: float = 1.5, b: float = 0.75, epsilon: float = 0.25):
        self.k1 = k1
        self.b = b
        self.epsilon = epsilon
        self.doc_len = []
        self.avgdl = 0.0
        self.doc_count = 0
        self.corpus_size = 0
        self.idf = {}
        self.doc_freqs = []
        self._inverted_index = {}

    def fit(self, corpus_tokens: List[List[str]]):
        self.corpus_size = len(corpus_tokens)
        if self.corpus_size == 0:
            self.avgdl = 0.0
            return

        self.doc_len = [len(doc) for doc in corpus_tokens]
        self.avgdl = sum(self.doc_len) / self.corpus_size

        # Document frequencies for terms
        df = {}
        self.doc_freqs = []
        for doc in corpus_tokens:
            frequencies = {}
            for token in doc:
                frequencies[token] = frequencies.get(token, 0) + 1
            self.doc_freqs.append(frequencies)
            for token in frequencies:
                df[token] = df.get(token, 0) + 1

        # Calculate IDF for each term
        idf = {}
        negative_idfs = []
        for word, freq in df.items():
            # Standard BM25 IDF formula with smoothing
            idf_score = math.log((self.corpus_size - freq + 0.5) / (freq + 0.5) + 1.0)
            idf[word] = idf_score
            if idf_score < 0:
                negative_idfs.append(word)

        # Handle negative IDFs using average IDF epsilon floors
        if idf:
            average_idf = sum(idf.values()) / len(idf)
            eps_idf = self.epsilon * average_idf
            for word in negative_idfs:
                idf[word] = eps_idf

        self.idf = idf

        self._inverted_index = {}
        for doc_idx, freqs in enumerate(self.doc_freqs):
            for term in freqs:
                if term not in self._inverted_index:
                    self._inverted_index[term] = []
                self._inverted_index[term].append(doc_idx)

    def get_scores(self, query_tokens: List[str]) -> List[float]:
        scores = [0.0] * self.corpus_size
        if self.corpus_size == 0 or not query_tokens:
            return scores

        for token in query_tokens:
            if token not in self.idf:
                continue
            idf = self.idf[token]
            for i in self._inverted_index.get(token, []):
                freq = self.doc_freqs[i][token]
                doc_len = self.doc_len[i]
                numerator = freq * (self.k1 + 1)
                denominator = freq + self.k1 * (1 - self.b + self.b * (doc_len / self.avgdl))
                scores[i] += idf * (numerator / denominator)

        return scores

    def _rebuild_inverted_index(self):
        self._inverted_index = {}
        for doc_idx, freqs in enumerate(self.doc_freqs):
            for term in freqs:
                if term not in self._inverted_index:
                    self._inverted_index[term] = []
                self._inverted_index[term].append(doc_idx)


class BM25Retriever:
    """
    BM25 Search Retriever matching TFIDFRetriever interface.
    """
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.bm25 = None
        self.documents = []
        self.tokenized_corpus = []

    def fit(self, documents: List[Dict[str, Any]]):
        if not documents:
            self.clear()
            return
        self.documents = documents
        self.tokenized_corpus = [_tokenize(doc.get("text", "")) for doc in documents]
        self.bm25 = BM25Okapi(k1=self.k1, b=self.b)
        self.bm25.fit(self.tokenized_corpus)

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if not self.bm25 or not self.documents or not query.strip():
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)
        max_score = max(scores) if scores else 1.0

        # Sort indices by score descending
        sorted_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

        results = []
        for idx in sorted_indices[:top_k]:
            score = scores[idx]
            if score > 0:
                doc = self.documents[idx].copy()
                doc['score'] = float(score)
                # Normalized BM25 score (0 to 1 range)
                doc['score_normalized'] = float(score / max_score) if max_score > 0 else float(score)
                results.append(doc)

        return results

    def clear(self):
        self.bm25 = None
        self.documents = []
        self.tokenized_corpus = []

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = {
            "bm25": self.bm25,
            "documents": self.documents
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)

    def load(self, path: str) -> bool:
        if os.path.exists(path):
            try:
                with open(path, 'rb') as f:
                    data = pickle.load(f)
                    self.bm25 = data["bm25"]
                    self.documents = data["documents"]
                    self.tokenized_corpus = []
                    # Rebuild inverted index for backward compatibility with pre-Phase-7 models
                    if self.bm25 is not None and not getattr(self.bm25, '_inverted_index', None):
                        self.bm25._rebuild_inverted_index()
                return True
            except Exception as e:
                print(f"Error loading BM25 index: {e}")
                return False
        return False
