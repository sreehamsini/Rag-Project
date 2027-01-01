from typing import List, Dict, Any, Callable
from ..base import BaseRetriever, BaseLLMClient

class MultiQueryRetriever:
    def __init__(self, search_func: Callable, llm_client: BaseLLMClient, num_queries: int = 3):
        """
        search_func: A function that takes (query, top_k) and returns List[Dict].
        """
        self.search_func = search_func
        self.llm_client = llm_client
        self.num_queries = num_queries

    def generate_queries(self, original_query: str) -> List[str]:
        """Generates variations of the original query using the LLM."""
        if not self.llm_client:
            return [original_query]

        prompt = f"""
        Task: You are an AI research assistant. Generate {self.num_queries} alternative versions of the user's search query to improve information retrieval from a vector database.
        These versions should cover different perspectives or terminology while maintaining the core intent.
        
        User Query: "{original_query}"
        
        Output only the alternative queries, one per line. No numbers or prefixes.
        """
        
        try:
            response = self.llm_client.generate(prompt)
            if response.startswith(("Error:", "OpenAI Error:")):
                return [original_query]
            queries = [q.strip() for q in response.split('\n') if q.strip()][:self.num_queries]
            # Always include the original query
            if original_query not in queries:
                queries.append(original_query)
            return queries
        except Exception:
            return [original_query]

    def search(self, query: str, top_k: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """Searches using multiple query variations and merges results."""
        queries = self.generate_queries(query)
        all_results = []
        
        for q in queries:
            # Call the passed search function (basic search)
            results = self.search_func(q, top_k, **kwargs)
            all_results.extend(results)
            
        # Merge and deduplicate
        unique_results = {}
        for res in all_results:
            # Use chunk_id or a hash of text as unique key
            uid = res.get('chunk_id') or str(hash(res['text']))
            if uid not in unique_results:
                unique_results[uid] = res
            else:
                # Keep the highest score
                if res.get('score', 0) > unique_results[uid].get('score', 0):
                    unique_results[uid] = res
        
        merged_list = list(unique_results.values())
        merged_list.sort(key=lambda x: x.get('score', 0), reverse=True)
        
        return merged_list[:top_k]
