from typing import List, Dict, Any, Optional
import os
import re
import logging
from ..rag_config import config

logger = logging.getLogger("RAGProject.Chunker")

_nltk_available = None

def check_nltk() -> bool:
    global _nltk_available
    if _nltk_available is None:
        try:
            import nltk.tokenize
            _nltk_available = True
        except ImportError:
            _nltk_available = False
    return _nltk_available

def split_sentences(text: str) -> List[str]:
    """Splits text into sentences using NLTK or regex fallback."""
    if not text:
        return []
    if check_nltk():
        try:
            from nltk.tokenize import sent_tokenize
            return sent_tokenize(text)
        except Exception:
            pass
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if s.strip()]

class Chunker:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50, strategy: str = "fixed"):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.strategy = strategy
        self.last_chunking_metrics = {}

    def chunk(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Chunks a list of documents with metadata propagation, provenance, and diagnostic metrics."""
        all_chunks = []
        
        for doc in documents:
            text = doc.get("text", "")
            if not text:
                continue
            
            doc_metadata = doc.get("metadata", {})
            doc_type = (doc_metadata.get("document_type") or os.path.splitext(doc.get("source", ""))[-1].replace('.', '').lower()) or "txt"
            strategy_to_use = getattr(config, "CHUNK_STRATEGY_MAP", {}).get(doc_type, self.strategy)
            
            if strategy_to_use == "sentence_aware":
                chunks_info = self._sentence_aware_chunk_with_offsets(text)
            elif strategy_to_use == "parent_child":
                parent_child_chunks = self._parent_child_chunk(doc)
                all_chunks.extend(parent_child_chunks)
                continue
            elif strategy_to_use == "semantic":
                chunks_info = self._semantic_chunk_with_offsets(text)
            elif strategy_to_use == "row":
                all_chunks.extend(self._row_chunk(doc))
                continue
            elif strategy_to_use == "record":
                all_chunks.extend(self._record_chunk(doc))
                continue
            elif strategy_to_use == "slide":
                all_chunks.extend(self._slide_chunk(doc))
                continue
            elif strategy_to_use == "passthrough":
                all_chunks.extend(self._passthrough_chunk(doc))
                continue
            else:
                chunks_info = self._fixed_size_chunk_with_offsets(text)
                
            total_doc_chunks = len(chunks_info)
            
            for i, info in enumerate(chunks_info):
                chunk_doc = doc.copy()
                chunk_doc["text"] = info["text"]
                chunk_doc["chunk_id"] = f"{doc.get('source')}_{i}"
                
                # Extended metadata & provenance (Requirements 4 & 9)
                merged_meta = {
                    **doc_metadata,
                    "chunk_index": i,
                    "chunk_position": i + 1,
                    "total_chunks": total_doc_chunks,
                    "strategy": self.strategy,
                    "document_type": doc_type,
                    "language": doc_metadata.get("language", "en"),
                    "start_char": info.get("start_char", 0),
                    "end_char": info.get("end_char", len(info["text"])),
                    "start_word": info.get("start_word", 0),
                    "end_word": info.get("end_word", len(info["text"].split())),
                    "paragraph_index": doc_metadata.get("paragraph_index", 0),
                    "page_number": doc_metadata.get("page_number") or doc_metadata.get("page", 1),
                    "source_section": doc_metadata.get("source_section") or doc_metadata.get("section", ""),
                    "last_modified": doc_metadata.get("last_modified", "")
                }
                
                chunk_doc["metadata"] = merged_meta
                chunk_doc["start_char"] = merged_meta["start_char"]
                chunk_doc["end_char"] = merged_meta["end_char"]
                chunk_doc["start_word"] = merged_meta["start_word"]
                chunk_doc["end_word"] = merged_meta["end_word"]
                
                all_chunks.append(chunk_doc)
                
        # Diagnostic Quality Metrics (Requirement 8)
        self._compute_and_log_metrics(all_chunks)
        return all_chunks

    def _compute_and_log_metrics(self, chunks: List[Dict[str, Any]]):
        if not chunks:
            self.last_chunking_metrics = {}
            return
            
        lengths = [len(c.get("text", "").split()) for c in chunks]
        total_chunks = len(chunks)
        avg_len = sum(lengths) / total_chunks if total_chunks > 0 else 0
        min_len = min(lengths) if lengths else 0
        max_len = max(lengths) if lengths else 0
        overlap_pct = (self.chunk_overlap / float(self.chunk_size)) * 100.0 if self.chunk_size > 0 else 0.0

        self.last_chunking_metrics = {
            "total_chunk_count": total_chunks,
            "average_chunk_length": round(avg_len, 2),
            "min_chunk_length": min_len,
            "max_chunk_length": max_len,
            "overlap_percentage": round(overlap_pct, 2)
        }
        
        logger.info(f"Chunker Quality Metrics: total_chunks={total_chunks}, avg_words={round(avg_len, 1)}, min={min_len}, max={max_len}, overlap={round(overlap_pct, 1)}%")

    def _fixed_size_chunk_with_offsets(self, text: str) -> List[Dict[str, Any]]:
        words = text.split()
        chunks = []
        step = max(1, self.chunk_size - self.chunk_overlap)
        
        for i in range(0, len(words), step):
            chunk_words = words[i:i + self.chunk_size]
            chunk_text = " ".join(chunk_words)
            
            # Estimate character offsets
            start_char = text.find(chunk_words[0]) if chunk_words else 0
            end_char = start_char + len(chunk_text)
            
            chunks.append({
                "text": chunk_text,
                "start_word": i,
                "end_word": i + len(chunk_words),
                "start_char": start_char,
                "end_char": end_char
            })
            if i + self.chunk_size >= len(words):
                break
        return chunks

    def _sentence_aware_chunk_with_offsets(self, text: str) -> List[Dict[str, Any]]:
        sentences = split_sentences(text)
        if not sentences:
            return self._fixed_size_chunk_with_offsets(text)

        chunks = []
        current_words = []
        current_word_count = 0
        word_cursor = 0
        chunk_start_word = 0

        for sentence in sentences:
            s_words = sentence.split()
            s_len = len(s_words)

            if current_word_count + s_len > self.chunk_size and current_words:
                c_text = " ".join(current_words)
                chunks.append({
                    "text": c_text,
                    "start_word": chunk_start_word,
                    "end_word": chunk_start_word + len(current_words),
                    "start_char": text.find(current_words[0]) if current_words else 0,
                    "end_char": (text.find(current_words[0]) if current_words else 0) + len(c_text)
                })
                
                # Overlap
                overlap_words = []
                overlap_count = 0
                for s in reversed(current_words):
                    if overlap_count + 1 <= self.chunk_overlap:
                        overlap_words.insert(0, s)
                        overlap_count += 1
                    else:
                        break
                current_words = overlap_words
                current_word_count = len(current_words)
                chunk_start_word = word_cursor - current_word_count

            current_words.extend(s_words)
            current_word_count += s_len
            word_cursor += s_len

        if current_words:
            c_text = " ".join(current_words)
            chunks.append({
                "text": c_text,
                "start_word": chunk_start_word,
                "end_word": chunk_start_word + len(current_words),
                "start_char": text.find(current_words[0]) if current_words else 0,
                "end_char": (text.find(current_words[0]) if current_words else 0) + len(c_text)
            })

        return chunks

    def _parent_child_chunk(self, doc: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generates parent chunks and child chunks with explicit positional offsets."""
        text = doc.get("text", "")
        parent_size = self.chunk_size * 3
        words = text.split()
        parent_chunks = []
        
        step = max(1, parent_size - self.chunk_overlap * 2)
        for p_idx, i in enumerate(range(0, len(words), step)):
            p_words = words[i:i + parent_size]
            p_text = " ".join(p_words)
            p_id = f"parent_{doc.get('source')}_{p_idx}"
            parent_chunks.append({
                "parent_id": p_id,
                "text": p_text,
                "p_start_word": i,
                "p_end_word": i + len(p_words)
            })
            if i + parent_size >= len(words):
                break

        child_docs = []
        child_count = 0
        doc_metadata = doc.get("metadata", {})
        doc_type = doc_metadata.get("document_type") or "txt"

        for p in parent_chunks:
            p_text = p["text"]
            p_words = p_text.split()
            child_info_list = self._sentence_aware_chunk_with_offsets(p_text)
            
            for c_idx, c_info in enumerate(child_info_list):
                c_text = c_info["text"]
                c_words = c_text.split()
                
                # Calculate explicit positional offsets relative to parent (Requirement 2)
                p_start_w = c_info["start_word"]
                p_end_w = c_info["end_word"]
                
                # Global offsets relative to full document
                global_start_w = p["p_start_word"] + p_start_w
                global_end_w = p["p_start_word"] + p_end_w

                c_doc = doc.copy()
                c_doc["text"] = c_text
                c_doc["chunk_id"] = f"{doc.get('source')}_{child_count}"
                c_doc["parent_id"] = p["parent_id"]
                c_doc["parent_text"] = p_text
                c_doc["parent_start_word"] = p_start_w
                c_doc["parent_end_word"] = p_end_w
                
                c_doc["metadata"] = {
                    **doc_metadata,
                    "chunk_index": child_count,
                    "chunk_position": child_count + 1,
                    "parent_id": p["parent_id"],
                    "parent_start_word": p_start_w,
                    "parent_end_word": p_end_w,
                    "strategy": "parent_child",
                    "document_type": doc_type,
                    "language": doc_metadata.get("language", "en"),
                    "start_word": global_start_w,
                    "end_word": global_end_w,
                    "start_char": c_info.get("start_char", 0),
                    "end_char": c_info.get("end_char", len(c_text)),
                    "paragraph_index": doc_metadata.get("paragraph_index", 0),
                    "page_number": doc_metadata.get("page_number") or doc_metadata.get("page", 1),
                    "source_section": doc_metadata.get("source_section") or doc_metadata.get("section", ""),
                    "last_modified": doc_metadata.get("last_modified", "")
                }
                child_docs.append(c_doc)
                child_count += 1

        for cd in child_docs:
            cd["metadata"]["total_chunks"] = len(child_docs)

        return child_docs

    def _semantic_chunk_with_offsets(self, text: str) -> List[Dict[str, Any]]:
        """
        Multi-signal semantic chunking using:
        1. Jaccard similarity between adjacent sentences
        2. Paragraph boundaries (\n\n)
        3. Heading detection (#, ALL CAPS, Section)
        4. Punctuation cues (?, !, ;)
        5. Topic transition indicators ('however', 'therefore', 'furthermore', 'in conclusion', etc.)
        """
        sentences = split_sentences(text)
        if len(sentences) <= 1:
            return [{
                "text": text,
                "start_word": 0,
                "end_word": len(text.split()),
                "start_char": 0,
                "end_char": len(text)
            }]

        transition_words = {
            "however", "therefore", "furthermore", "moreover", "consequently",
            "meanwhile", "in conclusion", "subsequently", "nevertheless",
            "nonetheless", "on the other hand", "as a result", "finally", "next"
        }

        def _jaccard_sim(s1: str, s2: str) -> float:
            w1 = set(re.findall(r'\w+', s1.lower()))
            w2 = set(re.findall(r'\w+', s2.lower()))
            if not w1 or not w2: return 0.0
            return len(w1 & w2) / float(len(w1 | w2))

        def _is_heading(s: str) -> bool:
            s_strip = s.strip()
            if s_strip.startswith('#') or re.match(r'^(heading|\d+(\.\d+)*\s|[A-Z0-9\s_]{4,}:)', s_strip, re.IGNORECASE):
                return True
            if s_strip.isupper() and len(s_strip.split()) < 8:
                return True
            return False

        chunks = []
        current_sentences = [sentences[0]]
        word_cursor = len(sentences[0].split())
        chunk_start_word = 0

        for i in range(1, len(sentences)):
            s_prev = sentences[i - 1]
            s_curr = sentences[i]
            
            sim = _jaccard_sim(s_prev, s_curr)
            boundary_score = 1.0 - sim
            
            # Multi-signal boosts (Requirement 1)
            if _is_heading(s_curr):
                boundary_score += 0.6
            if any(s_curr.lower().startswith(tw) for tw in transition_words):
                boundary_score += 0.4
            if any(punct in s_prev for punct in ['?', '!', ';']):
                boundary_score += 0.2
            if '\n' in s_prev or '\n' in s_curr:
                boundary_score += 0.3

            current_len = sum(len(s.split()) for s in current_sentences)
            s_curr_len = len(s_curr.split())

            # Split trigger
            if (boundary_score >= 0.75 and current_len >= self.chunk_overlap) or (current_len + s_curr_len >= self.chunk_size):
                c_text = " ".join(current_sentences)
                chunks.append({
                    "text": c_text,
                    "start_word": chunk_start_word,
                    "end_word": chunk_start_word + current_len,
                    "start_char": text.find(current_sentences[0][0:20]) if current_sentences else 0,
                    "end_char": (text.find(current_sentences[0][0:20]) if current_sentences else 0) + len(c_text)
                })
                chunk_start_word = word_cursor
                current_sentences = [s_curr]
            else:
                current_sentences.append(s_curr)

            word_cursor += s_curr_len

        if current_sentences:
            c_text = " ".join(current_sentences)
            current_len = sum(len(s.split()) for s in current_sentences)
            chunks.append({
                "text": c_text,
                "start_word": chunk_start_word,
                "end_word": chunk_start_word + current_len,
                "start_char": text.find(current_sentences[0][0:20]) if current_sentences else 0,
                "end_char": (text.find(current_sentences[0][0:20]) if current_sentences else 0) + len(c_text)
            })

        return chunks

    def _row_chunk(self, doc: Dict[str, Any]) -> List[Dict[str, Any]]:
        return [doc]
        
    def _record_chunk(self, doc: Dict[str, Any]) -> List[Dict[str, Any]]:
        return [doc]
        
    def _slide_chunk(self, doc: Dict[str, Any]) -> List[Dict[str, Any]]:
        return [doc]
        
    def _passthrough_chunk(self, doc: Dict[str, Any]) -> List[Dict[str, Any]]:
        return [doc]
