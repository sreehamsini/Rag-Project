import os
import time
import gc
import re
from typing import List, Dict, Any, Iterator
from concurrent.futures import ThreadPoolExecutor

from .preprocessing.loader import Loader
from .preprocessing.chunker import Chunker
from .preprocessing.source_registry import SourceRegistry
from .retrieval.retriever_router import RetrieverRouter
from .retrieval.reranker import CrossEncoderReranker
from .llm.fallback_manager import FallbackManager
from .llm.prompt_builder import PromptBuilder
from .llm.api_client import UniversalLLMClient, get_configured_api_configs, resolve_capability_config
from .llm.query_manager import QueryManager
from .llm.response_manager import ResponseManager
from .rag_config import config
from .utils.logger import logger
from .utils.instrumentation import metrics

from .translation.translator import Translator

class RAGPipeline:
    def __init__(self):
        self.loader = Loader()
        self.chunker = Chunker(
            chunk_size=config.CHUNK_SIZE, 
            chunk_overlap=config.CHUNK_OVERLAP,
            strategy=getattr(config, 'CHUNK_STRATEGY', 'fixed')
        )
        self.prompt_builder = PromptBuilder()
        self.retriever = None
        self.reranker = CrossEncoderReranker(model_name=config.RERANK_MODEL_NAME) if config.RERANK_ENABLED else None
        self.llm_manager = None
        self.query_manager = None
        self.response_manager = None
        self.translator = Translator()
        self.current_mode = None
        self.chunks = []
        self.documents = []
        self.source_registry = SourceRegistry(config.SOURCE_REGISTRY_PATH)
        self.source_metadata = {}
        self.session_chunks = []
        self.session_retriever = None
        self.index_manager = None
        self.init_error = None

    def scan_source(self, source: str) -> Dict[str, Any]:
        return self.loader.get_source_info(source)

    def create_session_retriever(self, documents: List[Dict]) -> RetrieverRouter:
        """Create a temporary session retriever for the uploaded documents."""
        chunks = self.chunker.chunk(documents)
        session_retriever = RetrieverRouter(mode=self.current_mode or config.RETRIEVAL_MODE, hybrid_alpha=config.HYBRID_ALPHA)
        session_retriever.fit(chunks)
        logger.info(f"Created session index with {len(chunks)} temporary chunks.")
        return session_retriever

    def submit_source(self, source: str, metadata: Dict[str, Any] = None):
        """Submit a document for administrator review."""
        self.source_registry.add_pending_source(source, metadata)
        logger.info(f"Document submitted for review: {source}")

    def approve_source(self, source: str):
        """Approve a pending document and index it immediately."""
        if self.source_registry.approve_source(source):
            logger.info(f"Document approved: {source}. Triggering immediate index update.")
            # Trigger incremental initialization for this specific new source
            self.initialize(force_reload=False)
            return True
        return False

    def reject_source(self, source: str, reason: str = None):
        """Reject a pending document."""
        if self.source_registry.reject_source(source, reason):
            logger.info(f"Document rejected: {source}. Reason: {reason}")
            return True
        return False

    def initialize(self, mode: str = None, force_reload: bool = False, progress_callback=None):
        mode = mode or config.RETRIEVAL_MODE
        start_time = time.time()
        self.init_error = None
        
        def update_progress(stage, message, percent):
            if progress_callback: progress_callback(stage, message, percent)
            logger.info(f"[{stage}] {message}")

        # Determine index path early for possible fallback use
        index_base_path = os.path.join(config.PERSIST_DIR, "indexes", mode)

        try:
            # Lazy import to handle missing dependencies (faiss)
            from .vectordb.index_manager import IndexManager
            
            # 1. Setup Index Manager
            self.index_manager = IndexManager(index_base_path, self.get_active_embedding_model_name())
            
            # 2. Initialize Retriever Router
            self.retriever = RetrieverRouter(mode=mode, hybrid_alpha=config.HYBRID_ALPHA)
            
            # 3. Decision: Full Rebuild or Incremental?
            needs_rebuild = force_reload or self.index_manager.needs_full_rebuild()
            if needs_rebuild:
                logger.info(f"Full rebuild triggered. Reason: force_reload={force_reload}, needs_full_rebuild={self.index_manager.needs_full_rebuild()}")
            
            self.loader.seen_content_hashes.clear()

            # 4. Scan Filesystem
            update_progress("Scanning", "Scanning authorized sources...", 10)
            sources = self.source_registry.get_sources()
            all_current_files = []
            for src in sources:
                if src.startswith("C:\\") and not os.path.exists(src):
                    continue
                all_current_files.extend(self.loader.get_all_files(src))
            
            all_current_files = [os.path.normpath(f) for f in all_current_files]
                
            # 5. Identify Changes
            changes = self.index_manager.identify_changes(all_current_files)
            has_changes = any(changes[k] for k in ["new", "modified", "deleted"])
            
            logger.info(f"Summary: {len(changes['unchanged'])} unchanged, {len(changes['modified'])} modified, {len(changes['new'])} new, {len(changes['deleted'])} deleted.")

            if not needs_rebuild and not has_changes:
                update_progress("Loading", "No changes detected. Loading existing index...", 20)
                if self.retriever.load(index_base_path):
                    logger.info("Pipeline: Existing index loaded successfully.")
                    self._finalize_init(mode, start_time, update_progress)
                    return True
                else:
                    logger.warning("Pipeline: Failed to load existing index. Forcing rebuild.")
                    needs_rebuild = True

            # 6. Load current data if incremental
            if not needs_rebuild:
                success = self.retriever.load(index_base_path)
                logger.info(f"Pipeline: Incremental load status: {success}")
                if not success:
                    logger.warning("Pipeline: Incremental load failed, switching to full rebuild.")
                    needs_rebuild = True
                
            # 7. Process files
            to_process = all_current_files if needs_rebuild else (changes["new"] + changes["modified"])
            
            # Handle deletions incrementally by removing from manifest
            if changes["deleted"] and not needs_rebuild:
                 logger.info(f"Pipeline: Cleaning up manifest for {len(changes['deleted'])} deleted files.")
                 for f in changes["deleted"]:
                     self.index_manager.remove_file_from_manifest(f)
            
            if needs_rebuild:
                self.index_manager.reset_manifest()

            if to_process or (getattr(config, "INCREMENTAL_INDEXING_V2", False) and changes.get("deleted")):
                update_progress("Processing", f"Processing {len(to_process)} documents...", 40)
                
                all_new_chunks = []
                def _process_file(f_path):
                    try:
                        if not os.path.exists(f_path): return [], {}, f_path
                        docs = self.loader.load(f_path)
                        chunks = self.chunker.chunk(docs)
                        fp = self.index_manager.get_file_fingerprint(f_path)
                        return chunks, fp, f_path
                    except Exception as e:
                        logger.error(f"Error processing {f_path}: {e}")
                        return [], {}, f_path

                with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as executor:
                    results = list(executor.map(_process_file, to_process))
                
                chunks_count = 0
                for chunks, fp, f_path in results:
                    if chunks:
                        all_new_chunks.extend(chunks)
                        chunks_count += len(chunks)
                        self.index_manager.update_manifest_file(f_path, fp, len(chunks))
                        for src in sources:
                            if f_path.startswith(src):
                                 self.source_registry.update_file_metadata(src, f_path, fp)
                                 break
                
                logger.info(f"Pipeline: Generated {chunks_count} chunks from {len(to_process)} files.")

                # 8. Indexing
                update_progress("Indexing", f"Updating search indices...", 70)
                if needs_rebuild:
                    logger.info(f"Pipeline: Fitting new index with {len(all_new_chunks)} total chunks.")
                    self.retriever.fit(all_new_chunks)
                else:
                    logger.info(f"Pipeline: Updating existing index with {len(all_new_chunks)} new chunks.")
                    if getattr(config, "INCREMENTAL_INDEXING_V2", False):
                        if self.retriever.transformer_retriever:
                            deleted_paths = set(changes.get("deleted", []) + changes.get("modified", []))
                            if deleted_paths:
                                vs = self.retriever.transformer_retriever.vector_store
                                t0 = time.time()
                                for path in deleted_paths:
                                    vs.remove_documents_by_source(path)
                                t1 = time.time()
                                logger.info(f"Performance: Vector removal {t1-t0:.4f}s")
                                
                            if all_new_chunks:
                                t_emb_start = time.time()
                                self.retriever.transformer_retriever.fit(all_new_chunks)
                                t_emb_end = time.time()
                                logger.info(f"Performance: Embedding NEW chunks {t_emb_end - t_emb_start:.4f}s")
                                    
                        processed_paths = set(os.path.normpath(p) for p in to_process)
                        deleted_paths = set(os.path.normpath(p) for p in changes.get("deleted", []))
                        excluded = processed_paths | deleted_paths

                        existing_chunks = [
                            c for c in self.retriever.tfidf_retriever.documents
                            if os.path.normpath(c.get("source", "")) not in excluded
                        ]
                        all_chunks_for_bm25 = existing_chunks + all_new_chunks
                        self.retriever.tfidf_retriever.fit(all_chunks_for_bm25)
                    else:
                        if self.retriever.transformer_retriever:
                            self.retriever.transformer_retriever.fit(all_new_chunks)
                            all_chunks = self.retriever.transformer_retriever.vector_store.documents
                        else:
                            # Fallback for non-transformer setups
                            processed_paths = set(os.path.normpath(p) for p in to_process)
                            all_chunks = [c for c in self.retriever.tfidf_retriever.documents if os.path.normpath(c.get('source', '')) not in processed_paths]
                            all_chunks.extend(all_new_chunks)
                        
                        self.retriever.tfidf_retriever.fit(all_chunks)

                logger.info(f"Pipeline: Saving search indices to {index_base_path}")
                self.retriever.save(index_base_path)
            else:
                logger.info("Pipeline: No files to process.")

            gc.collect()
            self._finalize_init(mode, start_time, update_progress)
            return True
        except Exception as e:
            logger.error(f"Pipeline Initialization Failed: {e}")
            self.init_error = str(e)
            # Fallback to basic tfidf retriever if possible
            try:
                self.retriever = RetrieverRouter(mode="tfidf")
                # Attempt to load existing TF-IDF index
                self.retriever.load(index_base_path)
                self._finalize_init("tfidf", start_time, update_progress)
                return True
            except Exception:
                return False

    def _finalize_init(self, mode, start_time, update_progress):
        self.current_mode = mode
        self._update_llm_clients()
        if self.llm_manager:
            self.query_manager = QueryManager(self.llm_manager)
            self.response_manager = ResponseManager(self.llm_manager)
            if self.llm_manager.clients:
                self.retriever.set_llm_client(self.llm_manager.clients[0])
        
        # Unified State Sync
        self.chunks = []
        if self.retriever:
            if self.retriever.transformer_retriever and self.retriever.transformer_retriever.vector_store:
                self.chunks = self.retriever.transformer_retriever.vector_store.documents
            
            if (not self.chunks or len(self.chunks) == 0) and self.retriever.tfidf_retriever:
                self.chunks = self.retriever.tfidf_retriever.documents
             
        # Path Healing: Map Windows paths to local Linux paths if they exist in the project
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        healed_sources = {}
        
        for c in self.chunks:
            src = c.get("source", "")
            if not src: continue
            
            if src not in healed_sources:
                if (src.startswith("C:\\") or "\\" in src) and not os.path.exists(src):
                    filename = src.split("\\")[-1]
                    checks = [
                        os.path.join(project_root, "rag_project", "rag_project", "data", "temp", filename),
                        os.path.join(project_root, "content", filename),
                        os.path.join(project_root, filename)
                    ]
                    found = False
                    for p in checks:
                        if os.path.exists(p):
                            healed_sources[src] = p
                            found = True
                            break
                    if not found:
                        healed_sources[src] = src
                else:
                    healed_sources[src] = src
            
            c["source"] = healed_sources[src]

        self.documents = [{"source": src} for src in sorted(list(set(c.get("source", "Unknown") for c in self.chunks)))]

        update_progress("Finalizing", f"System ready. Loaded {len(self.chunks)} chunks.", 100)
        self.source_metadata = {
            "mode": mode,
            "total_chunks": len(self.chunks),
            "total_documents": len(self.documents),
            "startup_time": f"{time.time() - start_time:.2f}s",
            "error": self.init_error
        }

        # 10-C: Startup Health Summary
        try:
            bm25_ready = "READY" if getattr(self.retriever, "tfidf_retriever", None) else "NOT AVAILABLE"
            faiss_ready = "READY" if getattr(self.retriever, "transformer_retriever", None) and getattr(self.retriever.transformer_retriever, "vector_store", None) else "NOT AVAILABLE"
            
            emb_model = self.get_active_embedding_model_name()
            default_dim = getattr(config, "OPENAI_EMBEDDING_DIMENSIONS", 1536)
            faiss_dim = getattr(self.retriever.transformer_retriever.vector_store.index, "d", default_dim) if faiss_ready == "READY" else "unknown"
            
            reranker_ready = "READY" if getattr(self, "reranker", None) else "NOT AVAILABLE"
            llm_active = len(self.llm_manager.clients) if getattr(self, "llm_manager", None) and getattr(self.llm_manager, "clients", None) else 0
            
            stt_ready = "READY" if getattr(self, "speech_to_text", None) else "NOT AVAILABLE"
            
            load_time = time.time() - start_time
            emb_ready = "READY" if faiss_ready == "READY" else "NOT AVAILABLE"
            
            health_summary = (
                f"\n[STARTUP HEALTH]\n"
                f"Mode: {mode} | Chunks: {len(self.chunks)} | BM25: {bm25_ready} | FAISS: {faiss_ready}\n"
                f"Embedding model: {emb_ready} ({emb_model}, dim={faiss_dim})\n"
                f"Reranker: {reranker_ready} | LLM backends: {llm_active} active\n"
                f"STT: {stt_ready}\n"
                f"Index load time: {load_time:.2f}s"
            )
            logger.info(health_summary)
        except Exception as e:
            logger.debug(f"Failed to generate startup health summary: {e}")

    def _heuristic_answer(self, query: str, chunks: List[Dict]) -> str:
        """Generates a simple extraction-based answer when LLM API is unavailable."""
        if not chunks:
            return "Intelligence engine offline. No relevant documents found to summarize."
            
        response = "### 🛡️ Heuristic Insight (API Key Missing)\n"
        response += "*Note: No API key is configured. Extracting direct matches from documentation.*\n\n"
        
        # Simple extraction logic: take the most relevant sentence containing query keywords
        query_words = set(re.findall(r'\w+', query.lower()))
        
        extracted_facts = []
        seen_text = set()
        
        for chunk in chunks[:3]:
            text = chunk.get("text", "")
            sentences = re.split(r'(?<=[.!?]) +', text)
            for s in sentences:
                s_lower = s.lower()
                if any(w in s_lower for w in query_words) and s not in seen_text:
                    extracted_facts.append(s.strip())
                    seen_text.add(s)
                    if len(extracted_facts) >= 5: break
            if len(extracted_facts) >= 5: break
            
        if extracted_facts:
            response += "**Extracted Key Points:**\n"
            for fact in extracted_facts:
                response += f"- {fact}\n"
        else:
                # Fallback if no specific sentences match keywords
            response += "**Top Document Context:**\n"
            response += chunks[0].get("text", "")[:400] + "..."
            
        response += f"\n\n[Primary Source: {chunks[0].get('source', 'Unknown').split(os.sep)[-1]}]"
        return response

    def stream_query(self, query: str, top_k: int = 5, threshold: float = 0.0, history: List[Dict] = None, generation_config: Dict = None, debug: bool = False, stop_event = None, session_retriever = None) -> Iterator[Dict[str, Any]]:
        query_id = metrics.generate_query_id()
        logger.info(f"Incoming request: {query!r} [Query ID: {query_id}]")
        has_error = False
        start_time = time.time()
        
        try:
            if not self.retriever:
                logger.error("Search engine not initialized.")
                yield "Search engine initialization failed. Please check system logs."
                return

            # 1. Intent Classification
            intent_info = {"intent": "SEARCH", "filters": {}, "is_factual": True}
            if self.query_manager:
                intent_info = self.query_manager.classify_intent(query)
                logger.info(f"Detected intent: {intent_info.get('intent')} (Factual: {intent_info.get('is_factual')})")

            intent = intent_info.get("intent")
            is_factual = intent_info.get("is_factual", True)
            
            # 2. Conversational Route (Early Exit)
            if not is_factual and intent != "CONTINUE":
                logger.info(f"Routing to conversational path (skipping retrieval) for intent: {intent}")
                if self.llm_manager and self.llm_manager.clients:
                    prompt = self.prompt_builder.build_prompt(query, [], history=history, intent=intent)
                    logger.debug(f"Conversational prompt built for intent {intent}")
                    with metrics.span(query_id, "LLM"):
                        for chunk in self.llm_manager.stream_generate(prompt, **(generation_config or {})):
                            if stop_event and stop_event.is_set(): break
                            yield chunk
                    return
                else:
                    logger.warning("LLM Manager offline. Using conversational fallbacks.")
                    if intent == "GREETING": yield "Hi there! 👋 How can I help you today?"
                    elif intent == "THANKS": yield "You're welcome! Let me know if I can help with anything else."
                    elif intent == "FAREWELL": yield "Goodbye! Take care."
                    else: yield "I'm your AI assistant. I can help you find information from your knowledge base."
                    return

            # 3. Knowledge-Base Route (RAG Pipeline)
            logger.info(f"Triggering RAG pipeline for intent: {intent}")
            
            # 3.1 Query Rewriting (Context-aware)
            search_query = query
            if history and self.query_manager and intent != "CONTINUE":
                search_query = self.query_manager.rewrite_query(query, history)
                if search_query != query:
                    logger.info(f"Query rewritten for retrieval: {search_query!r}")

            # 3.2 Adaptive Retrieval
            relevant_chunks = []
            try:
                retrieve_k = top_k * 2 if self.reranker else top_k
                logger.info(f"Retrieval phase start: mode={self.current_mode}, query={search_query!r}, filters={intent_info.get('filters')}")
                
                with metrics.span(query_id, "RETRIEVAL"):
                    relevant_chunks = self.retriever.search(
                        search_query, 
                        top_k=retrieve_k, 
                        filters=intent_info.get('filters'),
                        intent=intent
                    )
                    
                    if session_retriever:
                        session_relevant = session_retriever.search(search_query, top_k=retrieve_k)
                        relevant_chunks.extend(session_relevant)
                        relevant_chunks.sort(key=lambda x: x.get('score', 0), reverse=True)
                    elif self.session_retriever: # Fallback for legacy calls
                        session_relevant = self.session_retriever.search(search_query, top_k=retrieve_k)
                        relevant_chunks.extend(session_relevant)
                        relevant_chunks.sort(key=lambda x: x.get('score', 0), reverse=True)
                
                logger.info(f"Retrieved {len(relevant_chunks)} candidate segments.")
            except Exception as e:
                has_error = True
                logger.error(f"Retrieval failure for query={search_query!r}: {e}")
                yield {"error": f"Retrieval stage failed: {e}"}

            # 3.3 Reranking
            if self.reranker and relevant_chunks and is_factual:
                logger.info(f"Applying cross-encoder reranking on {len(relevant_chunks)} candidates...")
                with metrics.span(query_id, "RERANK"):
                    relevant_chunks = self.reranker.rerank(search_query, relevant_chunks, top_n=top_k)
                
                # Log reranker statistics
                if relevant_chunks:
                    scores = [c.get('rerank_score', 0) for c in relevant_chunks]
                    max_score = max(scores)
                    min_score = min(scores)
                    avg_score = sum(scores) / len(scores)
                    logger.info(
                        f"Reranking complete. Statistics: max={max_score:.4f}, min={min_score:.4f}, avg={avg_score:.4f}, threshold={threshold}"
                    )
            else:
                relevant_chunks = relevant_chunks[:top_k]
                
            # 3.4 Expansion & Deduplication with Threshold Filtering
            unique_parents = {}
            final_retrieval_set = []
            
            # Bug 6: Logging for stages
            after_rerank_count = len(relevant_chunks)
            
            for chunk in relevant_chunks:
                # Bug 5: Score filtering - distinguish between retrieval and rerank score
                current_score = chunk.get('rerank_score') if 'rerank_score' in chunk else chunk.get('retrieval_score', chunk.get('score', 0))
                
                # Apply threshold filtering
                if is_factual and current_score < threshold:
                    continue
                
                # Bug 9: Parent expansion - preserve both child and parent text
                p_id = chunk.get("parent_id")
                if p_id and chunk.get("parent_text"):
                    if p_id not in unique_parents:
                        chunk["child_text"] = chunk.get("child_text") or chunk.get("text")
                        chunk["parent_text"] = chunk.get("parent_text")
                        # Optionally swap text for context if desired, but keep both in the object
                        chunk["text"] = chunk["parent_text"] 
                        unique_parents[p_id] = chunk
                        final_retrieval_set.append(chunk)
                else:
                    final_retrieval_set.append(chunk)

            # Fallback Logic: If filtering removed EVERYTHING, keep the top result(s)
            if not final_retrieval_set and relevant_chunks:
                fallback_n = min(3, len(relevant_chunks))
                logger.warning(f"All {len(relevant_chunks)} candidates were below threshold {threshold}. Applying fallback: keeping top {fallback_n} candidates.")
                for chunk in relevant_chunks[:fallback_n]:
                    final_retrieval_set.append(chunk)

            # Bug 6: More detailed logs
            after_threshold_count = len(final_retrieval_set)
            
            # 3.5 Context Compression / Optimization
            optimized_chunks = final_retrieval_set
            if self.response_manager and intent != "DOC_SEARCH":
                use_compression = len(final_retrieval_set) > 3 and intent == "SUMMARY"
                if use_compression: logger.info("Enabling LLM-based context compression.")
                optimized_chunks = self.response_manager.optimize_context(search_query, final_retrieval_set, use_compression=use_compression)

            # Bug 10: Fail clearly if no results
            if not optimized_chunks:
                if not relevant_chunks:
                    logger.warning("Retrieval returned zero candidates.")
                elif after_threshold_count == 0:
                    logger.warning(f"All {after_rerank_count} candidates were below threshold {threshold}.")
                else:
                    logger.warning("Context optimization removed all candidates.")

            retrieval_time = time.time() - start_time
            
            retrieval_info = {
                "intent": intent,
                "mode": self.current_mode,
                "retrieved_count": len(relevant_chunks),
                "after_rerank_count": after_rerank_count,
                "after_threshold_count": after_threshold_count,
                "optimized_count": len(optimized_chunks),
                "retrieval_time": f"{retrieval_time:.2f}s",
                "filters_used": intent_info.get("filters"),
                "query_rewritten": search_query != query
            }
            
            # Bug 6: Log all stages
            logger.info(
                f"Retrieval Pipeline Summary:\n"
                f"- Candidates: {retrieval_info['retrieved_count']}\n"
                f"- After Reranking: {retrieval_info['after_rerank_count']}\n"
                f"- After Threshold: {retrieval_info['after_threshold_count']}\n"
                f"- Final Context: {retrieval_info['optimized_count']}"
            )
            if self.current_mode == "auto":
                retrieval_info["auto_info"] = self.retriever.get_last_selection_info()

            # 4. UI/Debug Information Yield (Only for RAG path)
            logger.info(f"Yielding retrieval debug info. Found {len(optimized_chunks)} relevant chunks.")
            yield {"sources": final_retrieval_set, "retrieval_info": retrieval_info}

            # 5. Response Generation
            if self.llm_manager and self.llm_manager.clients:
                if optimized_chunks or intent in ["STATS", "DOCUMENT_LOOKUP"]:
                    prompt = self.prompt_builder.build_prompt(query, optimized_chunks, history=history, intent=intent)
                    logger.info(f"Generating RAG response for intent: {intent}")
                    
                    full_response = ""
                    with metrics.span(query_id, "LLM"):
                        for chunk in self.llm_manager.stream_generate(prompt, **(generation_config or {})):
                            if stop_event and stop_event.is_set():
                                yield "\n\n[Generation Interrupted by User]"
                                break
                            full_response += chunk
                            yield chunk
                    
                    # 6. Optional Groundedness Check (Post-generation)
                    if is_factual and optimized_chunks and self.response_manager:
                        logger.info("Performing groundedness validation...")
                        validation = self.response_manager.validate_groundedness(full_response, optimized_chunks)
                        if not validation["is_grounded"]:
                            logger.warning(f"Response may contain hallucinations: {validation['verification_reason']}")
                        yield {"validation": validation}
                else:
                    logger.info("No relevant context found. Generating fallback response.")
                    prompt = f"User Question: {query}\n\nSystem: I could not find relevant information in the knowledge base. Answer concisely based on general knowledge."
                    yield "I could not find specific documentation. Based on general knowledge: "
                    with metrics.span(query_id, "LLM"):
                        for chunk in self.llm_manager.stream_generate(prompt, **(generation_config or {})):
                            if stop_event and stop_event.is_set(): break
                            yield chunk
            else:
                logger.warning("LLM Manager offline. Using heuristic fallback.")
                yield self._heuristic_answer(query, final_retrieval_set)
        except Exception:
            has_error = True
            raise
        finally:
            metrics.record_query_summary(query_id, time.time() - start_time, has_error)

    def translate_response(self, text: str, target_lang: str) -> str:
        return self.translator.translate(text, target_lang)

    def get_active_model_label(self) -> str:
        if self.llm_manager and self.llm_manager.clients:
            first_client = self.llm_manager.clients[0]
            return getattr(first_client, "label", getattr(first_client, "model_name", "API"))
        return "API"

    def get_active_embedding_model_name(self) -> str:
        emb_cfg = resolve_capability_config("embeddings")
        if emb_cfg and emb_cfg.embedding_model:
            return f"{emb_cfg.provider}:{emb_cfg.embedding_model}"
        return getattr(config, "EMBEDDING_MODEL_NAME", "unknown")

    def _update_llm_clients(self):
        clients = []
        api_configs = get_configured_api_configs()
        if api_configs:
            for api_cfg in api_configs:
                try:
                    client = UniversalLLMClient(api_config=api_cfg, timeout=config.LLM_TIMEOUT)
                    if client.is_available:
                        clients.append(client)
                        logger.info(f"Configured API LLM client: {client.label}")
                except Exception:
                    logger.exception(f"Unable to configure API LLM client for provider: {api_cfg.provider}")
        else:
            logger.warning("No API keys found in environment or .env. LLM generation disabled.")

        if clients:
            self.llm_manager = FallbackManager(clients)
        else:
            self.llm_manager = None
            logger.warning("No API LLM clients available.")
