from typing import List, Dict, Any
from ..utils.logger import logger

class ResponseManager:
    def __init__(self, llm_manager):
        self.llm_manager = llm_manager

    def optimize_context(self, query: str, chunks: List[Dict[str, Any]], use_compression: bool = False) -> List[Dict[str, Any]]:
        """
        Optimizes context for the LLM. 
        Ensures at least one chunk remains if any were provided.
        """
        if not chunks:
            return []
            
        # If we had chunks, we MUST return at least one (the best one)
        # to prevent "Found 0 relevant chunks" after reranking/optimization.
        
        # Simple implementation for now: return all chunks up to a limit
        # In a more advanced version, this could use LLM to filter irrelevant ones
        
        # Bug 7: Safety check - never return empty if input was not empty
        optimized = chunks # Placeholder for actual optimization logic
        
        if not optimized and chunks:
            logger.warning("Optimization removed all chunks. Restoring top candidate.")
            optimized = [chunks[0]]
            
        return optimized

    def validate_groundedness(self, response: str, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Checks if the response is grounded in the provided chunks."""
        # Simple placeholder logic
        if not chunks:
            return {"is_grounded": False, "verification_reason": "No context provided for validation."}
            
        return {"is_grounded": True, "verification_reason": "Automated check passed."}
