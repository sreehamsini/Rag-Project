from typing import List, Dict, Any
import re

class QueryManager:
    def __init__(self, llm_manager):
        self.llm_manager = llm_manager

    def classify_intent(self, query: str) -> Dict[str, Any]:
        """Detects the user's intent using heuristic rules and LLM if available."""
        query_lower = query.lower().strip()
        
        # 1. Heuristic Detection (Fast)
        
        # Document ID Lookup (Enterprise Requirement)
        doc_id_match = re.search(r'DOC\d{4}', query.upper())
        if doc_id_match:
            return {
                "intent": "DOCUMENT_LOOKUP", 
                "doc_id": doc_id_match.group(0),
                "is_factual": True,
                "filters": {"doc_id": doc_id_match.group(0)}
            }

        # Bug 8: Metadata Queries Detection
        metadata_keywords = ["domain", "filename", "author", "department", "document type", "file count", "document count", "many documents", "how many"]
        if any(w in query_lower for w in metadata_keywords):
             # Try to extract potential filter values
             filters = {}
             if "domain" in query_lower:
                 match = re.search(r'domain ["\'](.*?)["\']', query_lower)
                 if match: filters["domain"] = match.group(1)
                 else:
                     # Check if it mentions "Policies" or other common domains
                     for domain in ["policies", "hr", "it", "finance"]:
                         if domain in query_lower:
                             filters["domain"] = domain
                             break
             
             return {"intent": "METADATA_QUERY", "is_factual": True, "filters": filters}

        # Document Listing / Search
        if any(w in query_lower for w in ["show all documents", "list documents", "find documents", "search policies", "find hr policies", "show reports"]):
            return {"intent": "DOC_SEARCH", "is_factual": True, "filters": {}}

        # Conversation Intents
        if any(query_lower.startswith(w) for w in ["hi", "hello", "hey", "greetings"]):
            return {"intent": "GREETING", "is_factual": False}
        if any(w in query_lower for w in ["thank you", "thanks", "thx"]):
            return {"intent": "THANKS", "is_factual": False}
        if any(w in query_lower for w in ["bye", "goodbye", "exit"]):
            return {"intent": "FAREWELL", "is_factual": False}

        # Task Specific Intents
        if "summarize" in query_lower or "summary" in query_lower:
            return {"intent": "SUMMARY", "is_factual": True, "filters": {}}
        if "translate" in query_lower:
            return {"intent": "TRANSLATION", "is_factual": False, "filters": {}}
        if any(w in query_lower for w in ["compare", "difference between", "versus", " vs "]):
            return {"intent": "COMPARISON", "is_factual": True, "filters": {}}
        if any(w in query_lower for w in ["who is", "what is", "where is", "when did", "how to"]):
            return {"intent": "QA", "is_factual": True, "filters": {}}

        # 2. LLM-based refinement (if available and not already classified as non-factual)
        # In a production-grade system, we'd use a small prompt to classify intent accurately.
        # For offline CPU optimization, we stick to heuristics unless complex.
        
        return {"intent": "SEARCH", "is_factual": True, "filters": {}}

    def rewrite_query(self, query: str, history: List[Dict]) -> str:
        """Rewrites ambiguous queries based on conversation history."""
        if not history:
            return query
            
        # Example: "What about methodology?" -> "What does the previously referenced document explain about methodology?"
        # For now, we only rewrite if the query is very short or contains demonstrative pronouns
        demonstratives = ["it", "that", "this", "they", "those", "these", "there", "here"]
        if len(query.split()) < 5 or any(w in query.lower().split() for w in demonstratives):
            if self.llm_manager:
                rewrite_prompt = (
                    "Given the conversation history and the latest user query, rewrite the query to be a standalone, "
                    "context-complete search query. Preserve all Document IDs, file names, and quoted text.\n\n"
                    f"History:\n{self._format_history(history[-3:])}\n"
                    f"Query: {query}\n\n"
                    "Standalone Query:"
                )
                rewritten = self.llm_manager.generate(rewrite_prompt, num_predict=64, temperature=0).strip()
                if rewritten and len(rewritten) > 2 and not rewritten.startswith(("Error:", "OpenAI Error:")):
                    return rewritten
        
        return query

    def _format_history(self, history: List[Dict]) -> str:
        formatted = ""
        for msg in history:
            role = "User" if msg["role"] == "user" else "Assistant"
            formatted += f"{role}: {msg['content']}\n"
        return formatted
