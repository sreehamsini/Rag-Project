from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional

class BaseParser(ABC):
    @abstractmethod
    def parse(self, file_path: str) -> List[Dict[str, Any]]:
        """Parses a file and returns a list of documents with content and metadata."""
        pass

class BaseChunker(ABC):
    @abstractmethod
    def chunk(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Chunks documents into smaller segments."""
        pass

class BaseEmbedder(ABC):
    @abstractmethod
    def embed(self, texts: List[str]) -> List[List[float]]:
        """Generates embeddings for a list of texts."""
        pass

class BaseRetriever(ABC):
    @abstractmethod
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Searches for relevant chunks based on a query."""
        pass

    @abstractmethod
    def fit(self, chunks: List[Dict[str, Any]]):
        """Indexes the provided chunks."""
        pass

class BaseReranker(ABC):
    @abstractmethod
    def rerank(self, query: str, candidates: List[Dict[str, Any]], top_n: int = 5) -> List[Dict[str, Any]]:
        """Reranks candidates based on relevance to the query."""
        pass

class BaseLLMClient(ABC):
    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Generates a response from the LLM."""
        pass
