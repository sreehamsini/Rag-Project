import json
import os
import hashlib
from typing import List, Dict, Any

class SourceRegistry:
    def __init__(self, registry_path: str):
        self.registry_path = registry_path
        self.data = self._load_registry()

    def _load_registry(self) -> Dict[str, Any]:
        if os.path.exists(self.registry_path):
            with open(self.registry_path, 'r') as f:
                return json.load(f)
        return {"sources": {}, "pending": {}, "rejected": {}}

    def _save_registry(self):
        os.makedirs(os.path.dirname(self.registry_path), exist_ok=True)
        with open(self.registry_path, 'w') as f:
            json.dump(self.data, f, indent=2)

    def get_sources(self) -> List[str]:
        return list(self.data.get("sources", {}).keys())

    def get_pending_sources(self) -> Dict[str, Any]:
        return self.data.get("pending", {})

    def add_source(self, source: str):
        if source not in self.data["sources"]:
            self.data["sources"][source] = {
                "hash": "",
                "files": {}
            }
            self._save_registry()

    def remove_source(self, source: str):
        if source in self.data["sources"]:
            del self.data["sources"][source]
            self._save_registry()

    def add_pending_source(self, source: str, metadata: Dict[str, Any] = None):
        self.data["pending"][source] = metadata or {}
        self._save_registry()

    def approve_source(self, source: str) -> bool:
        if source in self.data["pending"]:
            metadata = self.data["pending"].pop(source)
            self.data["sources"][source] = {
                "hash": "", # To be filled during indexing
                "files": {}
            }
            self._save_registry()
            return True
        return False

    def reject_source(self, source: str, reason: str = None) -> bool:
        if source in self.data["pending"]:
            metadata = self.data["pending"].pop(source)
            metadata["rejection_reason"] = reason
            self.data["rejected"][source] = metadata
            self._save_registry()
            return True
        return False

    def update_file_metadata(self, source: str, file_path: str, fingerprint: Dict[str, Any]):
        if source in self.data["sources"]:
            self.data["sources"][source]["files"][file_path] = fingerprint
            self._save_registry()
