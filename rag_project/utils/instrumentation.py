import json
import os
import time
import uuid
import threading
import contextlib
from functools import wraps
from datetime import datetime, timezone
from typing import Optional, Dict, Any

from ..rag_config import config

def safe_telemetry(func):
    """Decorator to ensure telemetry failures never crash the main application."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception:
            # Silently fail on telemetry errors.
            # We explicitly do not log to the main logger to avoid spam/contention on failure.
            pass
    return wrapper

class MetricsCollector:
    """
    Lightweight, thread-safe collector for backend metrics and telemetry.
    All operations are strictly best-effort to ensure RAG pipelines never crash
    due to observability failures.
    """
    _instance = None
    _singleton_lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            with cls._singleton_lock:
                if cls._instance is None:
                    cls._instance = super(MetricsCollector, cls).__new__(cls)
        return cls._instance

    def __init__(self, log_file: str = None):
        if not hasattr(self, 'initialized'):
            with self._singleton_lock:
                if not hasattr(self, 'initialized'):
                    if log_file is None:
                        self.log_file = os.path.join(config.PERSIST_DIR, "telemetry.jsonl")
                    else:
                        self.log_file = log_file
                    
                    # Ensure directory exists safely
                    try:
                        os.makedirs(os.path.dirname(self.log_file), exist_ok=True)
                    except Exception:
                        pass
                    
                    self._write_lock = threading.Lock()
                    self.initialized = True

    @safe_telemetry
    def _write_event(self, event_type: str, payload: Dict[str, Any]):
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            **payload
        }
        
        # Serialize outside the lock to minimize contention
        line = json.dumps(event) + "\n"
        
        with self._write_lock:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(line)

    @safe_telemetry
    def generate_query_id(self) -> str:
        """Starts a query and returns a unique query ID (UUID)."""
        return str(uuid.uuid4())

    @contextlib.contextmanager
    def span(self, query_id: str, stage: str):
        """
        Context manager to time a specific stage of a query (e.g., 'BM25', 'FAISS', 'LLM').
        Records elapsed time and whether an exception occurred during the span.
        """
        start_time = time.time()
        error = False
        try:
            yield
        except Exception:
            error = True
            raise
        finally:
            try:
                elapsed = time.time() - start_time
                self._write_event("span", {
                    "query_id": query_id,
                    "stage": stage,
                    "elapsed_seconds": elapsed,
                    "error": error
                })
            except Exception:
                # Safe telemetry inline for the finally block
                pass

    @safe_telemetry
    def record_cache_event(self, query_id: str, hit: bool):
        """Record a semantic/exact cache hit or miss."""
        self._write_event("cache", {
            "query_id": query_id,
            "hit": hit
        })

    @safe_telemetry
    def record_indexing_event(self, files_processed: int, chunks_generated: int, elapsed_seconds: float):
        """Record the statistics of a completed indexing operation."""
        self._write_event("indexing", {
            "files_processed": files_processed,
            "chunks_generated": chunks_generated,
            "elapsed_seconds": elapsed_seconds
        })

    @safe_telemetry
    def record_query_summary(self, query_id: str, total_elapsed_seconds: float, has_error: bool = False):
        """Log a final summary event for a completed query."""
        self._write_event("query_summary", {
            "query_id": query_id,
            "total_elapsed_seconds": total_elapsed_seconds,
            "has_error": has_error
        })
        
# Global instance for easy import across modules
metrics = MetricsCollector()
