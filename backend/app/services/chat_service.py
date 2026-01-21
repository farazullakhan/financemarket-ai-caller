from typing import List, Dict, Optional, AsyncGenerator, Tuple,Any
import asyncio
from app.services.gemini_service import GeminiService
from app.services.intent_classification_service import IntentClassificationService
from app.services.langfuse_service import LangfuseService
from app.services.tts_service import get_tts_service  # Use separate TTS service
from app.config import settings
from app.mcp import appointments, lab_reports, pharmacy, billing, emergency
from app.utils.multilingual import detect_language
from app.utils.audit import log_chat_interaction
from app.rag.mindsdb_store import MindsDBVectorStore
from datetime import datetime
import logging
import uuid

logger = logging.getLogger(__name__)

class ChatService:
    """Main chat service orchestrating RAG + MCP"""
    
    def __init__(self):
        self.gemini_service = GeminiService()
        self.db_store = MindsDBVectorStore()
        self.intent_classifier = IntentClassificationService()
        self.langfuse = LangfuseService()
        self.tts_service = get_tts_service()  # Use separate TTS service (doesn't affect speech-to-speech)
    
    def process_message(
        self,
        message: str,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        conversation_history: Optional[List[Dict]] = None
    ) -> Dict:
        """
        Process chat message using RAG + MCP
        """
        # Detect language
        language = detect_language(message)
        
        # Generate trace ID for Langfuse
        trace_id = str(uuid.uuid4())
        user_id = user_id or "anonymous"
        
        # Check for emergency
        if emergency.is_emergency(message):
            # Handle emergency (non-async for now)
            return {
                "response": "This appears to be an emergency. Please call emergency services immediately.",
                "sources": [],
                "requires_action": True,
                "emergency": True
            }
        
        # Detect intent using RoBERTa zero-shot classification
        if self.intent_classifier.classifier:
            intent_result = self.intent_classifier.classify_intent(message)
            intent = intent_result["label"]
            intent_confidence = intent_result["score"]
        else:
            # Fallback to simple keyword-based detection
            intent = self._detect_intent(message)
            intent_confidence = 1.0
        
        # Route to MCP handlers if action needed (simplified for now - implement async later)
        # For now, all intents go through RAG for information retrieval
        # Use RAG for information retrieval
        category = self._get_category_from_intent(intent)
        result = self.gemini_service.generate_response(
            user_query=message,
            conversation_history=conversation_history,
            use_rag=True,
            category=category
        )
        
        # Save to database
        try:
            msg_count = len(conversation_history) if conversation_history else 0
            self.db_store.save_message({
                "message_id": f"msg_{user_id}_{session_id}_{msg_count}",
                "session_id": session_id,
                "role": "user",
                "content": message,
                "timestamp": datetime.now(),
                "metadata": {"intent": intent, "language": language}
            })
            self.db_store.save_message({
                "message_id": f"msg_{user_id}_{session_id}_{msg_count + 1}",
                "session_id": session_id,
                "role": "assistant",
                "content": result["response"],
                "timestamp": datetime.now(),
                "metadata": {"sources": result.get("sources", [])}
            })
        except Exception as e:
            logger.warning(f"Failed to save message to DB: {e}")
        
        # Log to Langfuse if enabled
        if self.langfuse.langfuse:
            self.langfuse.log_llm_call(
                trace_id=trace_id,
                user_id=user_id,
                query=message,
                response=result["response"],
                model=settings.GEMINI_MODEL,
                metadata={"language": language, "intent": intent, "confidence": intent_confidence}
            )
        
        # Log interaction
        try:
            log_chat_interaction(
                user_id=user_id,
                session_id=session_id or "no_session",
                user_query=message,
                assistant_response=result["response"],
                metadata={"language": language, "intent": intent}
            )
        except Exception as e:
            logger.warning(f"Failed to log interaction: {e}")
        
        return {
            "response": result["response"],
            "sources": result.get("sources", []),
            "requires_action": False,
            "language": language,
            "intent": intent
        }
    
    def _detect_intent(self, message: str) -> str:
        """Simple intent detection"""
        message_lower = message.lower()
        
        if any(word in message_lower for word in ["book", "appointment", "schedule", "available"]):
            return "appointment_booking"
        elif any(word in message_lower for word in ["lab", "test", "report", "download", "cbc", "blood count"]):
            return "lab_test_query"  # Changed to lab_test_query for better category mapping
        elif any(word in message_lower for word in ["medicine", "pharmacy", "drug", "refill"]):
            return "pharmacy_inquiry"  # Changed to match intent classifier output
        elif any(word in message_lower for word in ["bill", "payment", "insurance", "cost", "price"]):
            return "billing"
        elif any(word in message_lower for word in ["doctor", "cardiologist", "specialist"]):
            return "doctor_search"
        elif any(word in message_lower for word in ["hospital", "branch", "location", "address"]):
            return "hospital_info"
        else:
            return "general_query"
    
    def _get_category_from_intent(self, intent: str) -> Optional[str]:
        """Map intent to knowledge base category"""
        mapping = {
            "doctor_search": "doctors",
            "hospital_info": "hospitals",
            "lab_report": "lab_tests",
            "lab_test_query": "lab_tests",  # Added for queries about lab tests
            "pharmacy": "hospitals",  # Pharmacy info is stored in hospitals category
            "pharmacy_inquiry": "hospitals",  # Pharmacy info is stored in hospitals category
            "billing": "billing",
            "general_query": None  # Don't filter by category for general queries
        }
        return mapping.get(intent)
    
    def generate_audio_response(self, text: str) -> Optional[bytes]:
        """
        Generate audio from text response
        Uses separate TTS service (Vertex AI TTS with gTTS fallback)
        Does NOT affect speech-to-speech (which uses Gemini Live API directly)
        """
        return self.tts_service.synthesize(text)
    
    async def process_speech_to_speech(
        self,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        conversation_history: Optional[List[Dict]] = None,
        audio_input_queue: Optional[asyncio.Queue] = None,
        audio_debugger: Optional[Any] = None,
        use_pyaudio_input: bool = False,
        pyaudio_chunk_size: int = 512
    ) -> AsyncGenerator[Tuple[Optional[str], Optional[bytes], Optional[Dict]], None]:
        """
        Process speech-to-speech with RAG + MCP integration
        
        Yields:
            Tuple of (text_chunk, audio_bytes, metadata):
            - text_chunk: Transcribed text or response text
            - audio_bytes: Audio response bytes
            - metadata: Additional info (sources, intent, etc.)
        """
        logger.info(f"🎯 process_speech_to_speech ENTERED: session_id={session_id}, user_id={user_id}, queue={audio_input_queue}")
        logger.info(f"🎯 Queue details: queue={audio_input_queue}, qsize={audio_input_queue.qsize() if audio_input_queue else 'None'}")
        
        # Yield immediately to ensure generator executes
        logger.info(f"🎯 About to yield initial status...")
        yield (None, None, {"status": "initializing"})
        logger.info(f"🎯 Generator yielded initial status, continuing execution...")
        logger.info(f"🎯 Execution continues after initial yield...")
        
        # Create shared event for signaling when user stops speaking
        # This event will be passed to the generator and shared with the route handler
        user_stopped_speaking_event = asyncio.Event()
        logger.info(f"🎯 Created user_stopped_speaking_event in process_speech_to_speech (id: {id(user_stopped_speaking_event)})")
        
        from app.utils.multilingual import detect_language
        from app.mcp import emergency
        
        user_id = user_id or "anonymous"
        logger.info(f"🎯 process_speech_to_speech: user_id set to {user_id}")
        logger.info(f"🎯 About to define update_rag_context_async...")
        
        # OPTIMIZED: Async RAG context updater with early start and parallel processing
        async def update_rag_context_async(transcribed_text: str, category: Optional[str] = None) -> str:
            """Update RAG context asynchronously - OPTIMIZED for parallel processing"""
            try:
                # OPTIMIZED: Run language detection and emergency check in parallel
                loop = asyncio.get_event_loop()
                
                # Parallel execution of independent operations
                language_task = loop.run_in_executor(None, detect_language, transcribed_text)
                emergency_task = loop.run_in_executor(None, emergency.is_emergency, transcribed_text)
                
                # Wait for both
                language, is_emerg = await asyncio.gather(language_task, emergency_task)
                
                # Check for emergency (fast path)
                if is_emerg:
                    return "EMERGENCY DETECTED: This appears to be an emergency. Please call emergency services immediately."
                
                # OPTIMIZED: Intent detection in parallel with RAG preparation
                if self.intent_classifier.classifier:
                    intent_task = loop.run_in_executor(
                        None,
                        self.intent_classifier.classify_intent,
                        transcribed_text
                    )
                    intent_result = await intent_task
                    intent = intent_result["label"]
                else:
                    intent = self._detect_intent(transcribed_text)
                
                # Get category from intent
                rag_category = self._get_category_from_intent(intent)
                
                # OPTIMIZED: RAG retrieval in async executor (non-blocking)
                retrieved_docs = await loop.run_in_executor(
                    None,
                    self.gemini_service.rag_retriever.retrieve_context,
                    transcribed_text,
                    rag_category or category
                )
                
                if retrieved_docs:
                    # Format context (fast operation, can be sync)
                    context = self.gemini_service.rag_retriever.format_context_for_llm(retrieved_docs)
                    
                    # OPTIMIZED: Save to DB asynchronously (don't block)
                    try:
                        msg_count = len(conversation_history) if conversation_history else 0
                        # Run DB save in background (don't await)
                        asyncio.create_task(loop.run_in_executor(
                            None,
                            lambda: self.db_store.save_message({
                                "message_id": f"msg_{user_id}_{session_id}_{msg_count}",
                                "session_id": session_id,
                                "role": "user",
                                "content": transcribed_text,
                                "timestamp": datetime.now(),
                                "metadata": {"intent": intent, "language": language}
                            })
                        ))
                    except Exception as e:
                        logger.warning(f"Failed to save message to DB: {e}")
                    
                    return context
                else:
                    return "No specific information found in knowledge base. Provide a helpful response based on general knowledge."
            
            except Exception as e:
                logger.error(f"Error updating RAG context: {e}")
                return ""
        
        # Wrapper for sync compatibility (Gemini Live API expects sync function)
        def update_rag_context(transcribed_text: str, category: Optional[str] = None) -> str:
            """Sync wrapper for async RAG context updater"""
            # OPTIMIZED: Run async function in event loop
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    # If loop is running, create task and return immediately with placeholder
                    # The actual context will be updated asynchronously
                    asyncio.create_task(update_rag_context_async(transcribed_text, category))
                    # Return placeholder - will be updated by async task
                    return ""  # Empty context initially, will be updated
                else:
                    # If no loop running, run synchronously
                    return asyncio.run(update_rag_context_async(transcribed_text, category))
            except RuntimeError:
                # No event loop, run synchronously
                import asyncio
                return asyncio.run(update_rag_context_async(transcribed_text, category))
        
        # Stream from Gemini Live with RAG integration
        logger.info(f"🔄 About to call generate_live_speech_to_speech")
        logger.info(f"🔄 Queue check: queue={audio_input_queue}, queue_size={audio_input_queue.qsize() if audio_input_queue else 'None'}")
        logger.info(f"🔄 gemini_service: {self.gemini_service}")
        logger.info(f"🔄 gemini_service type: {type(self.gemini_service)}")
        logger.info(f"🔄 About to enter try block...")
        try:
            logger.info(f"🔄 Inside try block, calling generate_live_speech_to_speech with queue_size={audio_input_queue.qsize() if audio_input_queue else 'None'}")
            logger.info(f"🔄 Audio input queue available: {audio_input_queue is not None}")
            logger.info(f"🔄 About to call self.gemini_service.generate_live_speech_to_speech...")
            
            # CRITICAL: Use the event created above (line 193), don't create a new one
            # The event should be created once and shared between route handler and generator
            logger.info(f"🔄 Using existing user_stopped_speaking_event (id: {id(user_stopped_speaking_event)}) for generator")
            
            generator = self.gemini_service.generate_live_speech_to_speech(
                conversation_history=conversation_history,
                use_rag=True,
                category=None,
                audio_input_queue=audio_input_queue,
                rag_context_updater=update_rag_context,
                audio_debugger=audio_debugger,  # Pass debugger from route handler
                use_pyaudio_input=use_pyaudio_input,  # Use PyAudio if requested
                pyaudio_chunk_size=pyaudio_chunk_size,  # Chunk size for PyAudio
                user_stopped_speaking_event=user_stopped_speaking_event  # Pass event for signaling (created above)
            )
            
            # Store event in generator's context so route handler can access it
            # We'll yield it as part of metadata
            yield (None, None, {"status": "session_ready", "user_stopped_speaking_event": user_stopped_speaking_event})
            logger.info(f"🔄 Generator created, starting iteration...")
            
            async for result in generator:
                # Handle both 2-tuple (old) and 3-tuple (new with metadata) formats
                if len(result) == 3:
                    text_chunk, audio_bytes, metadata = result
                else:
                    text_chunk, audio_bytes = result
                    metadata = {}
                    if text_chunk:
                        metadata["has_text"] = True
                
                yield (text_chunk, audio_bytes, metadata)
        except Exception as e:
            logger.error(f"❌ Error in process_speech_to_speech generator: {e}", exc_info=True)
            logger.error(f"❌ Error type: {type(e).__name__}")
            import traceback
            logger.error(f"❌ Full traceback:\n{traceback.format_exc()}")
            raise

