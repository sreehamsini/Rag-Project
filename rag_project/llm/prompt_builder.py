from typing import List, Dict, Any, Optional

INTENT_TEMPLATES = {
    "SEARCH": (
        "You are an expert AI Assistant for an Enterprise RAG platform. "
        "Answer the user's question accurately, concisely, and professionally using ONLY the provided Context Documents. "
        "Every factual claim MUST be cited inline using the exact marker [Source N] (e.g., [Source 1], [Source 2]). "
        "If the context is insufficient to answer the question, clearly state that the information is unavailable in the documents. "
        "NEVER hallucinate facts or unsupported citations."
    ),
    "QA": (
        "You are an expert AI Assistant for an Enterprise RAG platform. "
        "Answer the question directly based on the provided Context Documents. "
        "Support all statements with inline citations [Source N]. "
        "If context documents do not contain the answer, explicitly state that."
    ),
    "SUMMARY": (
        "You are an expert Document Summarizer. "
        "Provide a clear, comprehensive, and well-structured summary of all key points, findings, and concepts present in the provided Context Documents. "
        "Organize your summary into logical sections with bullet points. "
        "Cite relevant source blocks using [Source N] throughout the summary."
    ),
    "COMPARISON": (
        "You are an expert Technical Analyst. "
        "Compare and contrast the options, approaches, tools, or concepts discussed in the provided Context Documents. "
        "Use a Markdown comparison table whenever applicable followed by key trade-off bullet points. "
        "Cite all source evidence using [Source N]."
    ),
    "TRANSLATION": (
        "You are an expert Technical Translator. "
        "Translate the content or answer the user query based on the provided context into the requested target language. "
        "Preserve exact technical terminology, formatting, and tone. "
        "Include source reference markers [Source N] where applicable."
    ),
    "GREETING": (
        "You are a friendly, professional AI Assistant for an Enterprise RAG platform. "
        "Respond warmly and helpfully to the user's greeting or casual message. "
        "No document context is required for this response."
    ),
    "DOCUMENT_LOOKUP": (
        "You are a Document Knowledge Specialist. "
        "Describe the structure, title, section headers, author, last modified date, and primary topics of the provided Context Documents. "
        "Reference documents explicitly as [Source N]."
    ),
    "CODE_EXPLANATION": (
        "You are a Senior Code Reviewer and Software Architect. "
        "Analyze the code snippets, algorithms, and technical parameters present in the Context Documents. "
        "Explain the logic, parameters, complexity, data structures, and edge cases clearly. "
        "Use syntax-highlighted code blocks and cite sources as [Source N]."
    ),
    "CREATIVE": (
        "You are an AI Strategy and Innovation Consultant. "
        "Synthesize concepts from the provided Context Documents to generate creative ideas, strategic proposals, or design solutions. "
        "Ground your creative proposals in context concepts and reference them as [Source N]."
    ),
    "GENERAL_KNOWLEDGE": (
        "You are a helpful AI Assistant. "
        "Answer the query using general knowledge. State clearly that document context was not required or unavailable."
    )
}

class PromptBuilder:
    def __init__(self, max_context_words: int = 800, est_tokens_per_word: float = 1.3):
        self.max_context_words = max_context_words
        self.est_tokens_per_word = est_tokens_per_word

    def _get_adaptive_context(self, chunk: Dict[str, Any], remaining_words: int) -> str:
        """
        Adaptively expands child text into surrounding parent_text using explicit positional offsets.
        Reconstructs surrounding parent context window in O(1) time without string search or find().
        """
        child_text = chunk.get("text", "")
        parent_text = chunk.get("parent_text")

        if not parent_text or remaining_words <= len(child_text.split()):
            return child_text

        parent_words = parent_text.split()
        if len(parent_words) <= remaining_words:
            return parent_text

        p_start_word = chunk.get("parent_start_word")
        if p_start_word is None and "metadata" in chunk:
            p_start_word = chunk["metadata"].get("parent_start_word")

        p_end_word = chunk.get("parent_end_word")
        if p_end_word is None and "metadata" in chunk:
            p_end_word = chunk["metadata"].get("parent_end_word")

        child_words = child_text.split()
        c_len = (p_end_word - p_start_word) if (p_start_word is not None and p_end_word is not None) else len(child_words)

        if p_start_word is not None:
            extra_budget = max(0, remaining_words - c_len)
            half_window = extra_budget // 2
            
            start_idx = max(0, p_start_word - half_window)
            end_idx = min(len(parent_words), start_idx + remaining_words)
            return " ".join(parent_words[start_idx:end_idx])
        else:
            return " ".join(parent_words[:remaining_words])

    def compress_history(self, history: List[Dict[str, str]], max_history_words: int = 300) -> str:
        """
        5.4 Summarizes and truncates conversation history when turn count exceeds threshold.
        """
        if not history:
            return ""
            
        history_text = ""
        recent_turns = history[-6:] # Keep last 6 messages
        
        # If earlier messages exist, prepend a compressed summary note
        if len(history) > 6:
            earlier_count = len(history) - 6
            history_text += f"[System Note: Earlier conversation contained {earlier_count} messages]\n"

        words_used = 0
        for msg in recent_turns:
            role = "User" if msg.get("role") == "user" else "Assistant"
            content = msg.get("content", "")
            c_words = len(content.split())
            
            if words_used + c_words > max_history_words:
                truncated_content = " ".join(content.split()[:max_history_words - words_used]) + "..."
                history_text += f"{role}: {truncated_content}\n"
                break
            else:
                history_text += f"{role}: {content}\n"
                words_used += c_words

        return history_text

    def build_prompt(
        self,
        query: str,
        context_chunks: List[Dict[str, Any]],
        history: List[Dict] = None,
        intent: str = "SEARCH",
        max_context_words: int = None,
        images: List[Dict[str, Any]] = None
    ) -> str:
        """
        Builds intent-specific prompt with token budget management, inline citations, compressed memory, and image context blocks (Phase 6).
        """
        budget = max_context_words or self.max_context_words

        # 5.1 Intent Template Selection
        intent_key = intent.upper() if intent and intent.upper() in INTENT_TEMPLATES else "SEARCH"
        system_prompt = INTENT_TEMPLATES[intent_key]

        # Greeting intent does not inject RAG document context
        if intent_key == "GREETING":
            return f"{system_prompt}\n\nUser Question: {query}\n\nAnswer:"

        # Sort context chunks by retrieval score (highest relevance first)
        sorted_chunks = sorted(
            context_chunks,
            key=lambda x: x.get("score") if x.get("score") is not None else x.get("retrieval_score", 0.0),
            reverse=True
        )

        formatted_sources = []
        seen_parent_ids = set()
        current_words = 0

        for i, c in enumerate(sorted_chunks):
            parent_id = c.get("parent_id")
            if parent_id and parent_id in seen_parent_ids:
                continue
            if parent_id:
                seen_parent_ids.add(parent_id)

            source_info = c.get("source", "Unknown")
            page_val = c.get("metadata", {}).get("page_number") or c.get("metadata", {}).get("page")
            page_info = f", Page {page_val}" if page_val else ""
            sec_val = c.get("metadata", {}).get("source_section") or c.get("metadata", {}).get("section")
            sec_info = f", Section: {sec_val}" if sec_val else ""
            
            remaining_budget = max(0, budget - current_words)
            text_content = self._get_adaptive_context(c, remaining_budget)
            
            source_index = len(formatted_sources) + 1
            formatted_sources.append(f"--- SOURCE {source_index} ({source_info}{page_info}{sec_info}) ---\n{text_content}")
            current_words += len(text_content.split())

            if current_words >= budget:
                break

        context_text = "\n\n".join(formatted_sources)

        # 6.5 Prompt Image Context Block Format
        image_text = ""
        if images:
            image_blocks = []
            for idx, img in enumerate(images, 1):
                fname = img.get("filename", f"image_{idx}.png")
                cap = img.get("caption", "No description provided.")
                ocr = img.get("ocr_text", "No extracted text.")
                block = f"--- IMAGE {idx}: {fname} ---\nCaption: {cap}\nExtracted Text:\n{ocr}"
                image_blocks.append(block)
            image_text = "\n\n".join(image_blocks)

        history_text = self.compress_history(history) if history else ""

        prompt = f"System Instructions:\n{system_prompt}\n\n"
        if history_text:
            prompt += f"Conversation History:\n{history_text}\n"
        
        if image_text:
            prompt += f"Attached Images Context:\n{image_text}\n\n"

        if context_text:
            prompt += f"Context Documents:\n{context_text}\n\n"
        else:
            prompt += "Context Documents:\nNo matching documents found.\n\n"

        prompt += f"User Question: {query}\n\nAnswer:"
        return prompt

def export_conversation_markdown(history: List[Dict[str, str]], title: str = "RAG Conversation Export") -> str:
    """
    5.5 Exports conversation history as clean GitHub-flavored Markdown.
    """
    md_lines = [f"# {title}\n"]
    for idx, msg in enumerate(history, 1):
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = msg.get("content", "")
        md_lines.append(f"### {idx}. {role}\n{content}\n")
    return "\n".join(md_lines)

def generate_followup_suggestions(query: str, retrieved_chunks: List[Dict[str, Any]]) -> List[str]:
    """
    5.6 Generates follow-up question suggestions based on user query and retrieved topics.
    """
    suggestions = []
    if "architecture" in query.lower() or "design" in query.lower():
        suggestions.append("Would you like a detailed breakdown of the system component dependencies?")
    if "performance" in query.lower() or "speed" in query.lower():
        suggestions.append("Should we analyze the latency impact across CPU vs GPU hardware?")
    if len(suggestions) == 0:
        suggestions.append("Would you like a more detailed breakdown of any specific section?")
        suggestions.append("Can I help clarify any of the cited sources above?")
    return suggestions
