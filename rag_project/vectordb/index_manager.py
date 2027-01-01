import os
import json
import hashlib
import time
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
try:
    import faiss
except ImportError:
    faiss = None
from ..rag_config import config
from ..utils.logger import logger

class IndexManager:
    def __init__(self, index_path: str, embedding_model_name: str):
        self.index_path = index_path
        self.embedding_model_name = embedding_model_name
        self.manifest_path = f"{index_path}_manifest.json"
        self.manifest = self._load_manifest()

    def _load_manifest(self) -> Dict[str, Any]:
        if os.path.exists(self.manifest_path):
            try:
                with open(self.manifest_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                if 'logger' in globals():
                    logger.error(f"Failed to load manifest: {e}")
                else:
                    print(f"Failed to load manifest: {e}")
        return {
            "version": "1.0",
            "embedding_model": self.embedding_model_name,
            "chunk_size": config.CHUNK_SIZE,
            "chunk_overlap": config.CHUNK_OVERLAP,
            "chunk_strategy": getattr(config, 'CHUNK_STRATEGY', 'fixed'),
            "indexed_files": {} # file_path -> {hash, timestamp, chunk_ids}
        }

    def _save_manifest(self):
        temp_path = self.manifest_path + ".tmp"
        try:
            with open(temp_path, 'w', encoding='utf-8') as f:
                json.dump(self.manifest, f, ensure_ascii=False, indent=2)
            os.replace(temp_path, self.manifest_path)
        except Exception as e:
            if 'logger' in globals():
                logger.error(f"Failed to save manifest: {e}")
            else:
                print(f"Failed to save manifest: {e}")
            if os.path.exists(temp_path):
                try: os.remove(temp_path)
                except: pass

    def validate_config(self) -> bool:
        """Verifies if the current config matches the stored index manifest."""
        return (
            self.manifest.get("embedding_model") == self.embedding_model_name and
            self.manifest.get("chunk_size") == config.CHUNK_SIZE and
            self.manifest.get("chunk_overlap") == config.CHUNK_OVERLAP and
            self.manifest.get("chunk_strategy") == getattr(config, 'CHUNK_STRATEGY', 'fixed')
        )

    def get_file_fingerprint(self, file_path: str) -> Dict[str, Any]:
        if not os.path.exists(file_path):
            return {}
        
        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        
        stat = os.stat(file_path)
        return {
            "hash": sha256_hash.hexdigest(),
            "timestamp": stat.st_mtime,
            "size": stat.st_size
        }

    def identify_changes(self, current_files: List[str]) -> Dict[str, List[str]]:
        """Classifies files into unchanged, new, modified, or deleted."""
        changes = {"unchanged": [], "new": [], "modified": [], "deleted": []}
        indexed_files = self.manifest.get("indexed_files", {})
        
        seen_now = set(current_files)
        
        for f in current_files:
            fingerprint = self.get_file_fingerprint(f)
            if f not in indexed_files:
                changes["new"].append(f)
            else:
                stored = indexed_files[f]
                if stored.get("hash") == fingerprint["hash"]:
                    changes["unchanged"].append(f)
                else:
                    changes["modified"].append(f)
        
        for f in indexed_files:
            if f not in seen_now:
                changes["deleted"].append(f)
                
        return changes

    def update_manifest_file(self, file_path: str, fingerprint: Dict[str, Any], chunk_count: int):
        self.manifest["indexed_files"][file_path] = {
            **fingerprint,
            "chunk_count": chunk_count,
            "indexed_at": time.time()
        }
        self._save_manifest()

    def remove_file_from_manifest(self, file_path: str):
        if file_path in self.manifest["indexed_files"]:
            del self.manifest["indexed_files"][file_path]
            self._save_manifest()

    def reset_manifest(self):
        """Resets the manifest to the current live configuration and clears indexed files."""
        self.manifest = {
            "version": "1.0",
            "embedding_model": self.embedding_model_name,
            "chunk_size": config.CHUNK_SIZE,
            "chunk_overlap": config.CHUNK_OVERLAP,
            "chunk_strategy": getattr(config, 'CHUNK_STRATEGY', 'fixed'),
            "indexed_files": {}
        }
        self._save_manifest()

    def needs_full_rebuild(self) -> bool:
        """
        Determines if a full rebuild is needed by checking manifest existence,
        config validity, and presence of actual index files.
        """
        if not os.path.exists(self.manifest_path):
            if 'logger' in globals(): logger.info("IndexManager: Manifest missing, rebuild needed.")
            return True
            
        if not self.validate_config():
            if 'logger' in globals(): logger.info("IndexManager: Configuration mismatch, rebuild needed.")
            return True
            
        # Verify core index files exist
        core_files = [
            os.path.join(self.index_path, "tfidf.pkl"),
            os.path.join(self.index_path, "transformer", "faiss_index.index"),
            os.path.join(self.index_path, "transformer", "faiss_index.json")
        ]
        
        for f in core_files:
            if not os.path.exists(f):
                if 'logger' in globals(): logger.info(f"IndexManager: Core index file missing ({f}), rebuild needed.")
                return True
                
        return False
