import json
import os
import threading
from typing import Dict, Optional
from ..utils.logger import logger

class DocStore:
    def __init__(self):
        self._store: Dict[str, str] = {}
        self._lock = threading.RLock()

    def put(self, parent_id: str, parent_text: str):
        if not parent_id or not parent_text:
            return
        with self._lock:
            if parent_id not in self._store:
                self._store[parent_id] = parent_text

    def get(self, parent_id: str) -> Optional[str]:
        if not parent_id:
            return None
        with self._lock:
            return self._store.get(parent_id)

    def save(self, path: str):
        with self._lock:
            temp_path = f"{path}.tmp"
            try:
                with open(temp_path, 'w', encoding='utf-8') as f:
                    json.dump(self._store, f, separators=(",", ":"))
                if os.path.exists(path):
                    os.remove(path)
                os.rename(temp_path, path)
            except Exception as e:
                logger.error(f"DocStore: Failed to save to {path}: {e}")
                if os.path.exists(temp_path):
                    try:
                        os.remove(temp_path)
                    except:
                        pass
                raise e

    def load(self, path: str) -> bool:
        if not os.path.exists(path):
            return False
        with self._lock:
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    self._store = json.load(f)
                return True
            except Exception as e:
                logger.error(f"DocStore: Failed to load from {path}: {e}")
                return False

    def clear(self):
        with self._lock:
            self._store.clear()
