"""
WebSocket Routes for Real-time Chat
"""
from fastapi import WebSocket, WebSocketDisconnect
from fastapi.routing import APIRouter
import logging
import json
import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
from typing import Optional
import threading
from app.services.chat_service import ChatService
from app.services.intent_classification_service import IntentClassificationService
from app.config import settings

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)  # Show info, warnings and errors for WebSocket debugging
router = APIRouter()

# Removed audio_sent_flags - no longer needed with chunk-based streaming

# OPTIMIZED: Increased thread pool for parallel audio generation (more workers = faster)
audio_executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="audio_gen")

# OPTIMIZED: Cache service instance to avoid recreation
_chat_service_cache = None
_chat_service_lock = threading.Lock()

def get_chat_service():
    """Get cached chat service instance (faster)"""
    global _chat_service_cache
    if _chat_service_cache is None:
        with _chat_service_lock:
            if _chat_service_cache is None:
                from app.services.chat_service import ChatService
                _chat_service_cache = ChatService()
    return _chat_service_cache

# OPTIMIZED async audio generation - truly parallel, non-blocking
async def generate_audio_async(text: str) -> Optional[bytes]:
    """Generate audio in separate thread - OPTIMIZED with cached service, fully parallel"""
    try:
        # Use cached service (faster - no recreation)
        chat_service = get_chat_service()
        
        # Run in thread executor (non-blocking, truly parallel)
        # This doesn't block text streaming at all
        loop = asyncio.get_event_loop()
        audio_response = await loop.run_in_executor(
            audio_executor,
            chat_service.generate_audio_response,
            text
        )
        return audio_response
    except Exception as e:
        logger.warning(f"Error in async audio generation (fallback will be used): {type(e).__name__}")
        return None


# Initialize services (STT disabled - only text chat active)
# google_speech_service = GoogleSpeechService()  # DISABLED - STT not needed
chat_service = ChatService()
intent_classifier = IntentClassificationService()

class ConnectionManager:
    """Manages WebSocket connections"""
    
    def __init__(self):
        self.active_connections: list[WebSocket] = []
    
    async def connect(self, websocket: WebSocket):
        try:
            await websocket.accept()
            self.active_connections.append(websocket)
            logger.warning(f"✅ WebSocket accepted, total connections: {len(self.active_connections)}")
        except Exception as e:
            logger.error(f"❌ Error accepting WebSocket: {e}", exc_info=True)
            raise
    
    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)
    
    async def send_personal_message(self, message: dict, websocket: WebSocket):
        await websocket.send_json(message)
    
    async def broadcast(self, message: dict):
        for connection in self.active_connections:
            await connection.send_json(message)

manager = ConnectionManager()


@router.websocket("/ws/chat")
async def websocket_chat_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint for text-based chat with streaming support (with optional audio)
    """
    logger.warning(f"🔌 WebSocket connection attempt from {websocket.client}")
    try:
        await manager.connect(websocket)
        logger.warning(f"✅ WebSocket connected successfully")
    except Exception as e:
        logger.error(f"❌ WebSocket connection error: {e}", exc_info=True)
        return
    
    try:
        while True:
            data = await websocket.receive_text()
            message = json.loads(data)
            
            use_streaming = message.get("stream", True)  # Default to streaming
            user_text = message.get("text", "")
            session_id = message.get("session_id")
            user_id = message.get("user_id", "websocket_user")
            include_audio = message.get("include_audio", False)
            conversation_history = message.get("conversation_history", [])  # Get from message
            
            if use_streaming:
                # Generate session ID if not provided
                if not session_id:
                    session_id = f"msg_{id(websocket)}_{asyncio.get_event_loop().time()}"
                
                # Determine if we should use Live API
                use_live_api = settings.USE_GEMINI_LIVE and include_audio
                
                # Use Gemini Live API if enabled and audio is requested
                if use_live_api:
                    # Use Live API for native audio streaming
                    full_response = ""
                    text_chunk_counter = 0
                    audio_chunk_counter = 0
                    live_api_success = False
                    
                    try:
                        async for text_chunk, audio_bytes in chat_service.gemini_service.generate_live_audio_stream(
                            user_query=user_text,
                            conversation_history=conversation_history,
                            use_rag=True,
                            category=None
                        ):
                            live_api_success = True  # At least one chunk received
                            
                            # Send text chunk if available
                            if text_chunk:
                                full_response += text_chunk
                                text_chunk_counter += 1
                                await manager.send_personal_message({
                                    "type": "chunk",
                                    "chunk": text_chunk,
                                    "chunk_id": text_chunk_counter,
                                    "session_id": session_id
                                }, websocket)
                            
                            # Send audio chunk if available
                            if audio_bytes:
                                audio_chunk_counter += 1
                                audio_base64 = base64.b64encode(audio_bytes).decode('utf-8')
                                await manager.send_personal_message({
                                    "type": "audio_chunk",
                                    "audio_base64": audio_base64,
                                    "chunk_sequence": audio_chunk_counter,
                                    "text_chunk_id": text_chunk_counter,
                                    "session_id": session_id,
                                    "text": text_chunk or ""
                                }, websocket)
                                logger.info(f"✅ Live API audio chunk {audio_chunk_counter} sent for session {session_id}")
                        
                        # Send completion signal if Live API succeeded
                        if live_api_success:
                            completion = {
                                "type": "complete",
                                "response": full_response,
                                "full_response": full_response,
                                "session_id": session_id,
                                "total_audio_chunks": audio_chunk_counter
                            }
                            await manager.send_personal_message(completion, websocket)
                            use_live_api = True  # Don't fall back
                        else:
                            use_live_api = False  # Fall back to regular streaming
                    except Exception as e:
                        logger.error(f"❌ Gemini Live API error: {e}", exc_info=True)
                        # Fallback to regular streaming
                        use_live_api = False
                
                # Regular streaming with sentence-level TTS (fallback or when Live API disabled)
                if not use_live_api:
                    full_response = ""
                    sentence_buffer = ""  # Buffer for current sentence
                    text_chunk_counter = 0  # Track text chunk sequence
                    audio_chunk_counter = 0  # Track audio chunk sequence
                    
                    async def send_audio_chunk(text_chunk: str, chunk_seq: int, text_chunk_id: int):
                        """Generate and send audio for a text chunk immediately, linked to text chunk"""
                        try:
                            if text_chunk and text_chunk.strip():
                                # Generate audio for this text chunk (can be word, phrase, or sentence)
                                audio_response = await generate_audio_async(text_chunk.strip())
                                if audio_response:
                                    audio_base64 = base64.b64encode(audio_response).decode('utf-8')
                                    await manager.send_personal_message({
                                        "type": "audio_chunk",
                                        "audio_base64": audio_base64,
                                        "chunk_sequence": chunk_seq,
                                        "text_chunk_id": text_chunk_id,  # Link to text chunk
                                        "session_id": session_id,
                                        "text": text_chunk.strip()
                                    }, websocket)
                                    logger.info(f"✅ Audio chunk {chunk_seq} (text_chunk_id: {text_chunk_id}) sent for session {session_id}")
                        except Exception as e:
                            logger.warning(f"⚠️ Error generating audio chunk {chunk_seq}: {e}")
                    
                    # Stream text chunks and generate audio immediately as text arrives
                    sentence_buffer = ""  # Buffer for complete sentences (for sentence-level TTS quality)
                    
                    for chunk in chat_service.gemini_service.generate_response_stream(
                        user_query=user_text,
                        conversation_history=conversation_history,
                        use_rag=True,
                        category=None
                    ):
                        # Process all chunks (including whitespace for proper formatting)
                        if chunk is not None:
                            full_response += chunk
                            sentence_buffer += chunk
                            
                            # Send ALL text chunks immediately (for real-time streaming display)
                            text_chunk_counter += 1
                            await manager.send_personal_message({
                                "type": "chunk",
                                "chunk": chunk,
                                "chunk_id": text_chunk_counter,  # Add chunk ID for sync
                                "session_id": session_id
                            }, websocket)
                            
                            # Generate TTS immediately as sentences complete (real-time audio generation)
                            if include_audio:
                                # Check for complete sentences (ends with . ! ? or newline)
                                sentence_endings = ['.', '!', '?', '\n']
                                has_complete_sentence = any(sentence_buffer.rstrip().endswith(ending) for ending in sentence_endings)
                                
                                # Generate TTS for complete sentences immediately
                                if has_complete_sentence:
                                    sentences_to_tts = sentence_buffer.strip()
                                    sentence_buffer = ""  # Clear buffer
                                    
                                    if sentences_to_tts:
                                        # Generate and send audio immediately (parallel, non-blocking)
                                        audio_chunk_counter += 1
                                        asyncio.create_task(send_audio_chunk(sentences_to_tts, audio_chunk_counter, text_chunk_counter))
                                
                                # Also generate TTS if buffer gets too long (to prevent long delays)
                                elif len(sentence_buffer.strip()) > 100:
                                    # Generate TTS for accumulated text even without sentence end
                                    text_to_tts = sentence_buffer.strip()
                                    sentence_buffer = ""  # Clear buffer
                                    
                                    if text_to_tts:
                                        audio_chunk_counter += 1
                                        asyncio.create_task(send_audio_chunk(text_to_tts, audio_chunk_counter, text_chunk_counter))
                    
                    # Generate audio for any remaining text in buffer
                    if include_audio and sentence_buffer.strip():
                        audio_chunk_counter += 1
                        asyncio.create_task(send_audio_chunk(sentence_buffer.strip(), audio_chunk_counter, text_chunk_counter))
                    
                    # Send completion signal
                    completion = {
                        "type": "complete",
                        "response": full_response,
                        "full_response": full_response,
                        "session_id": session_id,
                        "total_audio_chunks": audio_chunk_counter
                    }
                    await manager.send_personal_message(completion, websocket)
                
            else:
                # Non-streaming mode (original behavior)
                result = chat_service.process_message(
                    message=user_text,
                    session_id=session_id,
                    user_id=user_id,
                    conversation_history=conversation_history  # Pass conversation history
                )
                
                # Generate audio if requested
                audio_response = None
                if include_audio:
                    audio_response = chat_service.generate_audio_response(result["response"])
                
                # Encode audio to base64 if available
                audio_base64 = None
                if audio_response:
                    audio_base64 = base64.b64encode(audio_response).decode('utf-8')
                
                # Send response
                response = {
                    "type": "complete",
                    "response": result["response"],
                    "full_response": result["response"],
                    "sources": result.get("sources", []),
                    "session_id": session_id,
                    "audio_base64": audio_base64,
                    "audio_bytes": audio_base64  # Alias for compatibility
                }
                await manager.send_personal_message(response, websocket)
    
    except WebSocketDisconnect:
        logger.warning(f"⚠️ WebSocket client disconnected")
        manager.disconnect(websocket)
    except Exception as e:
        logger.error(f"❌ WebSocket error: {e}", exc_info=True)
        manager.disconnect(websocket)
