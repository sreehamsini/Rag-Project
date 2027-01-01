import json
import re
from typing import List, Dict, Any, Optional

from ..base import BaseReranker
from ..llm.api_client import UniversalLLMClient
from ..utils.logger import logger


class CrossEncoderReranker(BaseReranker):
    """Reranks retrieval candidates using any configured API LLM provider."""

    def __init__(self, model_name: Optional[str] = None, api_key: Optional[str] = None):
        self.explicit_model = model_name or None
        self.api_key = api_key
        self.llm_client = UniversalLLMClient(model_name=self.explicit_model, api_key=api_key)
        self.model_name = self.llm_client.model_name

    def _get_client(self) -> Optional[UniversalLLMClient]:
        if not self.llm_client.is_available:
            self.llm_client = UniversalLLMClient(model_name=self.explicit_model, api_key=self.api_key)
            self.model_name = self.llm_client.model_name
        return self.llm_client if self.llm_client.is_available else None

    @staticmethod
    def _extract_json_payload(raw_text: str) -> Dict[str, Any]:
        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if match:
                return json.loads(match.group(0))
            raise

    def rerank(self, query: str, candidates: List[Dict[str, Any]], top_n: int = 5) -> List[Dict[str, Any]]:
        if not candidates:
            return []
        logger.info(f"Reranker start: candidates={len(candidates)}, top_n={top_n}")

        client = self._get_client()
        if not client:
            logger.warning("API reranker unavailable (no API key configured); preserving retrieval order.")
            return candidates[:min(top_n, len(candidates))]

        try:
            passages = []
            for idx, cand in enumerate(candidates):
                snippet = cand.get("text", "")[:500].replace("\n", " ").strip()
                passages.append(f"[{idx}] {snippet}")

            system_prompt = (
                "You are a search relevance judge. Score each passage from 0.0 (irrelevant) to 1.0 (highly relevant) "
                "for answering the user query. Return ONLY valid JSON with format: "
                '{"scores": [{"index": 0, "score": 0.95}, ...]} containing an entry for every passage index.'
            )
            user_prompt = f"Query: {query}\n\nPassages:\n" + "\n".join(passages)

            kwargs: Dict[str, Any] = {
                "system_prompt": system_prompt,
                "temperature": 0.0,
                "max_tokens": 512,
            }
            if client.provider in ("openai", "gemini"):
                kwargs["response_format"] = {"type": "json_object"}

            raw_content = client.generate(user_prompt, **kwargs)
            parsed = self._extract_json_payload(raw_content or "{}")

            score_map: Dict[int, float] = {}
            for entry in parsed.get("scores", []):
                try:
                    idx = int(entry["index"])
                    val = max(0.0, min(1.0, float(entry["score"])))
                    score_map[idx] = val
                except (KeyError, TypeError, ValueError):
                    continue

            for i, cand in enumerate(candidates):
                if "retrieval_score" not in cand:
                    cand["retrieval_score"] = cand.get("score", 0.0)
                score = score_map.get(i, 0.0)
                cand["rerank_score"] = float(score)
                cand["score"] = float(score)

            candidates.sort(key=lambda x: x.get("rerank_score", 0.0), reverse=True)
        except Exception:
            logger.exception("API reranking execution error; preserving retrieval order.")

        return candidates[:min(top_n, len(candidates))]
