from fastapi import WebSocket, WebSocketDisconnect
from fastapi.routing import APIRouter
import logging
import json
import base64
import asyncio
from typing import Optional
from app.services.chat_service import ChatService
from app.config import settings
from app.utils.debug_audio import AudioDebugger

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
router = APIRouter()

# Chat service instance (uses RAG + MCP)
chat_service = ChatService()

class ConnectionManager:
    """Manages WebSocket connections for speech-to-speech"""
    
    def __init__(self):
        self.active_connections: list[WebSocket] = []
        self.active_sessions: dict[str, WebSocket] = {}  # Track active sessions by session_id
        self.session_lock = asyncio.Lock()  # Global lock for session management
    
    async def connect(self, websocket: WebSocket):
        try:
            await websocket.accept()
            self.active_connections.append(websocket)
            logger.info(f"✅ Speech-to-speech WebSocket connected, total: {len(self.active_connections)}")
        except Exception as e:
            logger.error(f"❌ Error accepting WebSocket: {e}", exc_info=True)
            raise
    
    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        # Remove any sessions associated with this websocket
        sessions_to_remove = [sid for sid, ws in self.active_sessions.items() if ws == websocket]
        for sid in sessions_to_remove:
            del self.active_sessions[sid]
            logger.info(f"🗑️ Removed session {sid} from active sessions (websocket disconnected)")
    
    async def send_personal_message(self, message: dict, websocket: WebSocket):
        """Send message to WebSocket, handling closed connections gracefully"""
        try:
            # CRITICAL FIX: Try to send even if not in active_connections
            # The connection might have been removed prematurely but still be usable
            # Only skip if we can verify it's actually closed
            
            # Check WebSocket state first
            client_state = getattr(websocket, 'client_state', None)
            if client_state == 'DISCONNECTED':
                logger.warning(f"⚠️ WebSocket is disconnected, skipping message send")
                return
            
            # Check if WebSocket is still in active connections (warning only, don't skip)
            if websocket not in self.active_connections:
                logger.warning(f"⚠️ WebSocket not in active connections, but attempting to send anyway (may have been removed prematurely)")
                # Re-add to active connections if it's still usable
                try:
                    # Check if websocket is actually still open by checking its state
                    if hasattr(websocket, 'client_state') and websocket.client_state != 'DISCONNECTED':
                        if websocket not in self.active_connections:  # Double-check before adding
                            self.active_connections.append(websocket)
                            logger.info(f"✅ Re-added WebSocket to active connections")
                except Exception:
                    pass  # If we can't re-add, just try to send anyway
            
            # CRITICAL: Try to send even if not in active_connections
            # The connection might still be usable even if it was removed from the list
            await websocket.send_json(message)
        except (RuntimeError, ConnectionError, OSError) as e:
            # Handle closed WebSocket gracefully - these errors indicate connection is closed
            error_msg = str(e).lower()
            if 'close' in error_msg or 'disconnect' in error_msg or 'websocket.send' in error_msg:
                logger.debug(f"⚠️ WebSocket closed while sending message (expected): {type(e).__name__}")
                self.disconnect(websocket)
                return  # Don't re-raise - connection closed is expected in some cases
            else:
                # Other runtime/connection errors - log but don't crash
                logger.warning(f"⚠️ Connection error while sending message: {type(e).__name__}: {e}")
                self.disconnect(websocket)
                return
        except Exception as e:
            # Other unexpected errors - log but don't crash the whole handler
            logger.warning(f"⚠️ Unexpected error sending WebSocket message: {type(e).__name__}: {e}")
            # Don't re-raise - just log and continue

manager = ConnectionManager()


@router.websocket("/ws/speech-to-speech")
async def speech_to_speech_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint for bidirectional speech-to-speech using Gemini Live API
    Integrates RAG and MCP functionality (same as text chat)
    """
    # Generate unique connection ID to track this specific WebSocket connection
    connection_id = f"conn_{id(websocket)}_{asyncio.get_event_loop().time()}"
    logger.info(f"🔌 Speech-to-speech WebSocket connection attempt from {websocket.client} (connection_id={connection_id})")
    
    try:
        await manager.connect(websocket)
        logger.info(f"✅ Speech-to-speech WebSocket connected successfully (connection_id={connection_id}, total_connections={len(manager.active_connections)})")
    except Exception as e:
        logger.error(f"❌ WebSocket connection error: {e}", exc_info=True)
        return
    
    # Session state (no type annotations to allow nonlocal usage)
    session_id = None
    user_id = None
    conversation_history = []
    live_session_task = None
    # OPTIMIZED: Queue size balanced for latency vs. throughput
    # Smaller = lower latency but more blocking; Larger = less blocking but more buffering
    audio_input_queue = asyncio.Queue(maxsize=20)  # Increased from 10 to 20 to reduce blocking frequency
    session_ready = asyncio.Event()  # Event to signal when session is ready
    use_pyaudio = False  # PyAudio mode flag
    pyaudio_chunk_size = 512  # PyAudio chunk size
    welcome_message_sent = False  # Flag to prevent duplicate welcome messages
    start_message_lock = asyncio.Lock()  # Lock to prevent race condition on "start" message processing
    
    # Initialize audio debugger (enabled by default for debugging)
    audio_debugger: Optional[AudioDebugger] = None
    input_chunk_counter = 0  # Track input chunks for debugging
    
    # Shared mechanism to signal audio_stream_end to Gemini Live session
    # This will be set by the generator when session is ready
    user_stopped_speaking_event = None  # Initialize to None, will be set when session is ready
    send_audio_stream_end_callback = None
    
    # Timeout mechanism: Track when user stops speaking and ensure completion is sent
    stop_speaking_timeout_task = None
    response_received_flag = {"received": False}  # Shared flag to track if response was received
    completion_sent_flag = {"sent": False}  # Track if completion message was already sent to prevent duplicates
    
    try:
        # Initialize speech-to-speech handler with RAG + MCP
        chunk_counter = 0  # Track chunks at outer scope for exception handler
        full_response_text = ""  # Track full response text at outer scope for exception handler
        
        async def handle_live_session():
            """Handle bidirectional audio streaming with RAG + MCP"""
            nonlocal chunk_counter, user_stopped_speaking_event, stop_speaking_timeout_task, response_received_flag, completion_sent_flag, full_response_text
            try:
                # Wait for session to be initialized
                logger.info("⏳ Waiting for session initialization...")
                await session_ready.wait()
                logger.info(f"🎬 Starting live session handler for session: {session_id}")
                
                if not session_id:
                    logger.error("❌ Session ID is None, cannot start handler")
                    await manager.send_personal_message({
                        "type": "error",
                        "message": "Session initialization failed",
                        "session_id": None
                    }, websocket)
                    return
                
                chunk_counter = 0
                full_response_text = ""  # Reset for this session
                
                logger.info(f"🔄 Starting process_speech_to_speech generator...")
                logger.info(f"🔄 chat_service: {chat_service}, type: {type(chat_service)}")
                logger.info(f"🔄 About to call process_speech_to_speech with session_id={session_id}")
                
                # Create the generator first to see if it's created
                # Check if PyAudio mode is enabled (will bypass queue-based input)
                # Access outer scope variables (no nonlocal needed - just reading them)
                gen = chat_service.process_speech_to_speech(
                    session_id=session_id,
                    user_id=user_id,
                    conversation_history=conversation_history,
                    audio_input_queue=audio_input_queue if not use_pyaudio else None,  # Don't use queue if PyAudio enabled
                    audio_debugger=audio_debugger,  # Pass debugger to chat service
                    use_pyaudio_input=use_pyaudio,  # Enable PyAudio if requested
                    pyaudio_chunk_size=pyaudio_chunk_size  # Pass chunk size
                )
                logger.info(f"🔄 Generator created: {gen}, type: {type(gen)}")
                logger.info(f"🔄 Starting to iterate over generator...")
                logger.info(f"🔄 Generator is async generator: {hasattr(gen, '__anext__')}")
                
                try:
                    logger.info(f"🔄 About to enter async for loop...")
                    async for text_chunk, audio_bytes, metadata in gen:
                        logger.info(f"🔄 Got item from generator: text={bool(text_chunk)}, audio={bool(audio_bytes)}, metadata={metadata}")
                        logger.debug(f"📥 Received from generator: text={bool(text_chunk)}, audio={bool(audio_bytes)}, metadata={metadata}")
                        
                        # Check if this is the session_ready message with user_stopped_speaking_event
                        if metadata.get("status") == "session_ready" and "user_stopped_speaking_event" in metadata:
                            user_stopped_speaking_event = metadata["user_stopped_speaking_event"]
                            send_audio_stream_end_callback = metadata.get("send_audio_stream_end_callback")
                            logger.info("✅ Received user_stopped_speaking_event from generator - can now signal audio_stream_end")
                            if send_audio_stream_end_callback:
                                logger.info("✅ Received send_audio_stream_end_callback - can send immediately")
                            continue  # Skip this message, it's just metadata
                        
                        # Check if this is transcribed text (user input) or assistant response
                        is_transcription = metadata.get("is_transcription", False)
                        
                        # Send transcribed text (what user spoke) - display as user message
                        if text_chunk and is_transcription:
                            await manager.send_personal_message({
                                "type": "transcription",
                                "text": text_chunk,
                                "session_id": session_id
                            }, websocket)
                            logger.info(f"📝 Transcribed text: {text_chunk[:50]}...")
                        
                        # Send assistant text response
                        elif text_chunk and not is_transcription:
                            full_response_text += text_chunk  # Accumulate full response
                            await manager.send_personal_message({
                                "type": "text_chunk",
                                "text": text_chunk,
                                "session_id": session_id
                            }, websocket)
                        
                        # Send audio chunk if available (assistant response)
                        if audio_bytes:
                            chunk_counter += 1
                            
                            # CRITICAL FIX: Mark that we received a response and cancel timeout
                            response_received_flag["received"] = True
                            if stop_speaking_timeout_task and not stop_speaking_timeout_task.done():
                                stop_speaking_timeout_task.cancel()
                                logger.info(f"✅ Cancelled timeout task - audio response received")
                            
                            # DEBUG: Save output audio
                            if audio_debugger:
                                audio_debugger.save_output(
                                    audio_bytes=audio_bytes,
                                    chunk_index=chunk_counter,
                                    metadata={
                                        "text_chunk": text_chunk or "",
                                        "is_transcription": is_transcription
                                    },
                                    format="wav"
                                )
                                audio_debugger.log_event(
                                    "audio_output",
                                    f"Generated output audio chunk #{chunk_counter}",
                                    {
                                        "chunk_index": chunk_counter,
                                        "size_bytes": len(audio_bytes),
                                        "has_text": bool(text_chunk)
                                    }
                                )
                            
                            audio_base64 = base64.b64encode(audio_bytes).decode('utf-8')
                            
                            await manager.send_personal_message({
                                "type": "audio_chunk",
                                "audio_base64": audio_base64,
                                "text": text_chunk or "",
                                "session_id": session_id,
                                "chunk_sequence": chunk_counter
                            }, websocket)
                            logger.info(f"✅ Audio chunk {chunk_counter} sent for session {session_id}")
                        
                        # CRITICAL FIX: Also mark response received for text chunks
                        if text_chunk and not is_transcription:
                            response_received_flag["received"] = True
                            if stop_speaking_timeout_task and not stop_speaking_timeout_task.done():
                                stop_speaking_timeout_task.cancel()
                                logger.info(f"✅ Cancelled timeout task - text response received")
                    
                    # CRITICAL: Cancel timeout task if generator completes normally
                    if stop_speaking_timeout_task and not stop_speaking_timeout_task.done():
                        stop_speaking_timeout_task.cancel()
                        logger.info(f"✅ Cancelled timeout task - generator completed normally")
                    
                    # CRITICAL: Always send completion message to clear "Processing..." status
                    # Even if no chunks were processed, we need to notify the frontend
                    # But only send if not already sent (to prevent duplicates)
                    try:
                        if completion_sent_flag["sent"]:
                            logger.info(f"ℹ️ Completion already sent (likely by timeout), skipping duplicate")
                        elif chunk_counter > 0 or full_response_text:
                            # Normal completion with content
                            await manager.send_personal_message({
                                "type": "complete",
                                "response": full_response_text,
                                "full_response": full_response_text,
                                "session_id": session_id,
                                "total_audio_chunks": chunk_counter
                            }, websocket)
                            completion_sent_flag["sent"] = True
                            logger.info(f"✅ Speech-to-speech response complete for session {session_id} ({chunk_counter} chunks, {len(full_response_text)} chars)")
                        else:
                            # Session ended without processing anything - send empty completion to clear status
                            logger.warning(f"⚠️ No messages processed (0 chunks, 0 text) - sending empty completion to clear status")
                            await manager.send_personal_message({
                                "type": "complete",
                                "response": "",
                                "full_response": "",
                                "session_id": session_id,
                                "total_audio_chunks": 0,
                                "note": "Session ended without processing audio"
                            }, websocket)
                            completion_sent_flag["sent"] = True
                            logger.info(f"✅ Sent empty completion message to clear processing status")
                    except Exception as send_err:
                        logger.warning(f"⚠️ Could not send completion message (connection may be closed): {send_err}")
                except Exception as gen_error:
                    logger.error(f"❌ Error iterating over generator: {gen_error}", exc_info=True)
                    logger.error(f"❌ Generator error type: {type(gen_error).__name__}")
                    import traceback
                    logger.error(f"❌ Generator error traceback:\n{traceback.format_exc()}")
                    # Send error to client
                    try:
                        await manager.send_personal_message({
                            "type": "error",
                            "message": f"Generator error: {str(gen_error)}",
                            "session_id": session_id
                        }, websocket)
                    except:
                        pass
                    # Re-raise to let the outer exception handler deal with it
                    raise
            
            except Exception as e:
                logger.error(f"❌ Error in live session handler: {e}", exc_info=True)
                logger.error(f"❌ Error type: {type(e).__name__}")
                import traceback
                logger.error(f"❌ Full traceback:\n{traceback.format_exc()}")
                # Send error message to clear "Processing..." status
                try:
                    await manager.send_personal_message({
                        "type": "error",
                        "message": f"Session error: {str(e)}",
                        "session_id": session_id
                    }, websocket)
                    logger.info(f"✅ Sent error message to clear processing status")
                except Exception as send_err:
                    logger.warning(f"⚠️ Could not send error message (connection may be closed): {send_err}")
                # Also send completion to ensure status is cleared
                try:
                    await manager.send_personal_message({
                        "type": "complete",
                        "response": "",
                        "full_response": "",
                        "session_id": session_id,
                        "total_audio_chunks": 0,
                        "error": str(e)
                    }, websocket)
                except:
                    pass
        
        # Don't start handler yet - wait for "start" message first
        live_session_task = None
        
        # Main message loop
        while True:
            # Receive message from client
            try:
                data = await websocket.receive()
            except RuntimeError as e:
                # Handle disconnect message - WebSocket was closed
                if "disconnect" in str(e).lower() or "Cannot call" in str(e):
                    logger.info("🔌 WebSocket disconnected by client")
                    break
                logger.error(f"❌ Error receiving WebSocket message: {e}", exc_info=True)
                break
            except Exception as e:
                logger.error(f"❌ Error receiving WebSocket message: {e}", exc_info=True)
                break
            
            # Check for disconnect message
            if "type" in data and data.get("type") == "websocket.disconnect":
                logger.info("🔌 WebSocket disconnect message received")
                break
            
            # Log received data structure for debugging (only when needed)
            # logger.debug(f"📨 Raw WebSocket data: keys={list(data.keys()) if isinstance(data, dict) else 'not_dict'}, has_text={'text' in data}, has_bytes={'bytes' in data}")
            
            # Handle text messages (JSON)
            if "text" in data:
                try:
                    message = json.loads(data["text"])
                    msg_type = message.get("type")
                    
                    if msg_type == "start":
                        # CRITICAL: Use lock to make "start" message processing atomic
                        # This prevents race condition where two "start" messages arrive simultaneously
                        async with start_message_lock:
                            logger.info(f"📨 Received 'start' message on connection {connection_id} (current session_id={session_id}, welcome_sent={welcome_message_sent}, handler_running={live_session_task is not None and not live_session_task.done() if live_session_task else False})")
                            
                            # CRITICAL: Check if session is already initialized (inside lock)
                            # If session_id exists or welcome_message_sent is True, ignore duplicate start
                            if session_id is not None or welcome_message_sent:
                                logger.warning(f"⚠️ Start message received but session already initialized (session_id={session_id}, welcome_sent={welcome_message_sent}) - ignoring duplicate start")
                                await manager.send_personal_message({
                                    "type": "session_started",
                                    "session_id": session_id,
                                    "note": "Session already started"
                                }, websocket)
                                continue
                            
                            # CRITICAL: Check globally if this session_id already exists (across all connections)
                            # This prevents duplicate sessions even if multiple connections are established
                            proposed_session_id = message.get("session_id") or f"speech_{id(websocket)}_{asyncio.get_event_loop().time()}"
                            
                            async with manager.session_lock:
                                if proposed_session_id in manager.active_sessions:
                                    existing_conn = manager.active_sessions[proposed_session_id]
                                    logger.warning(f"⚠️ Session ID {proposed_session_id} already exists on another connection (existing_conn_id={id(existing_conn)}, new_conn_id={connection_id}) - ignoring duplicate")
                                    await manager.send_personal_message({
                                        "type": "error",
                                        "message": "Session already exists",
                                        "session_id": proposed_session_id
                                    }, websocket)
                                    continue
                                
                                # Register this session globally
                                manager.active_sessions[proposed_session_id] = websocket
                                logger.info(f"📝 Registered session {proposed_session_id} for connection {connection_id} (total_active_sessions={len(manager.active_sessions)})")
                            
                            # Set flag IMMEDIATELY before doing anything else to prevent race condition
                            welcome_message_sent = True
                            logger.info(f"🔒 Welcome message flag set for connection {connection_id} - preventing duplicates")
                            
                            # Use the proposed session ID
                            session_id = proposed_session_id
                            logger.info(f"🆔 Created new session ID: {session_id} for connection {connection_id}")
                            
                            user_id = message.get("user_id", f"user_{id(websocket)}")
                            conversation_history = message.get("conversation_history", [])
                            use_pyaudio = message.get("use_pyaudio", False)  # Optional: enable PyAudio input
                            pyaudio_chunk_size = message.get("pyaudio_chunk_size", 512)  # Optional: chunk size
                            logger.info(f"🎤 Started speech-to-speech session: {session_id}, use_pyaudio={use_pyaudio}")
                            
                            # Initialize audio debugger for this session
                            audio_debugger = AudioDebugger(session_id=session_id, enabled=True)
                            input_chunk_counter = 0
                            audio_debugger.log_event("session_started", f"Session started with user_id={user_id}")
                            logger.info(f"🎯 Audio debugger initialized for session {session_id}")
                            
                            # Signal that session is ready
                            session_ready.set()
                            
                            # Send welcome message as text (frontend will display it) - ONLY ONCE
                            # NOTE: In speech-to-speech mode, we don't generate TTS for the welcome message
                            # because Gemini Live API handles audio natively. The welcome message will be
                            # spoken naturally by the AI when the user starts the conversation.
                            welcome_text = "Hi, welcome to chat support of Apollo Hospital. How may I help you?"
                            await manager.send_personal_message({
                                "type": "text_chunk",
                                "text": welcome_text,
                                "session_id": session_id
                            }, websocket)
                            
                            # In speech-to-speech mode, skip TTS generation for welcome message
                            # The Gemini Live API will handle audio generation naturally
                            logger.info(f"ℹ️ Speech-to-speech mode: Skipping TTS for welcome message - Gemini Live API will handle audio natively")
                            
                            # NOW start the handler after session is initialized
                            # CRITICAL: Check if handler is already running to prevent duplicates
                            if live_session_task is None or live_session_task.done():
                                if live_session_task and live_session_task.done():
                                    logger.warning("⚠️ Previous handler task was done, starting new one")
                                live_session_task = asyncio.create_task(handle_live_session())
                                logger.info(f"🚀 Started live session handler task for session {session_id}")
                            else:
                                logger.warning(f"⚠️ Handler task already running, not starting duplicate (session_id={session_id})")
                            
                            await manager.send_personal_message({
                                "type": "session_started",
                                "session_id": session_id
                            }, websocket)
                    
                    elif msg_type == "end":
                        # End session
                        logger.info(f"🛑 Ending speech-to-speech session: {session_id}")
                        
                        # DEBUG: Save session summary
                        if audio_debugger:
                            audio_debugger.save_session_summary({
                                "input_chunks_received": input_chunk_counter,
                                "output_chunks_sent": chunk_counter if 'chunk_counter' in locals() else 0,
                                "final_queue_size": audio_input_queue.qsize(),
                                "conversation_history_length": len(conversation_history)
                            })
                            audio_debugger.log_event("session_ended", "Session ended by client")
                        
                        # Cancel timeout task if session is ending
                        if stop_speaking_timeout_task and not stop_speaking_timeout_task.done():
                            stop_speaking_timeout_task.cancel()
                        
                        if live_session_task:
                            live_session_task.cancel()
                        break
                    
                    elif msg_type == "audio":
                        # Audio input from client - send to Gemini Live (base64 format - fallback)
                        audio_base64 = message.get("audio_base64")
                        is_final = message.get("final", False)  # Check if this is the final chunk
                        logger.info(f"📤 Received audio message: base64_len={len(audio_base64) if audio_base64 else 0}, final={is_final}")
                        if audio_base64:
                            try:
                                # OPTIMIZED: Fast base64 decode (no error handling in hot path)
                                audio_bytes = base64.b64decode(audio_base64)
                                
                                # DEBUG: Save raw input audio
                                if audio_debugger:
                                    input_chunk_counter += 1
                                    audio_debugger.save_input_raw(
                                        audio_bytes=audio_bytes,
                                        chunk_index=input_chunk_counter,
                                        metadata={
                                            "is_final": is_final,
                                            "source": "base64_message",
                                            "queue_size_before": audio_input_queue.qsize()
                                        },
                                        format="webm"
                                    )
                                    audio_debugger.log_event(
                                        "audio_received",
                                        f"Received audio chunk #{input_chunk_counter}",
                                        {
                                            "chunk_index": input_chunk_counter,
                                            "size_bytes": len(audio_bytes),
                                            "is_final": is_final,
                                            "queue_size": audio_input_queue.qsize()
                                        }
                                    )
                                
                                logger.info(f"📤 Decoded audio: {len(audio_bytes)} bytes, queue_size={audio_input_queue.qsize()}")
                                # OPTIMIZED: Non-blocking queue put (immediate, no await delay)
                                # Use put_nowait if queue is not full to avoid blocking
                                try:
                                    audio_input_queue.put_nowait((audio_bytes, is_final))
                                    logger.info(f"✅ Audio chunk queued (non-blocking): {len(audio_bytes)} bytes, final={is_final}, new_queue_size={audio_input_queue.qsize()}")
                                    
                                    # DEBUG: Log queue state
                                    if audio_debugger:
                                        audio_debugger.save_queue_state(
                                            queue_size=audio_input_queue.qsize(),
                                            queue_maxsize=audio_input_queue.maxsize,
                                            metadata={"chunk_index": input_chunk_counter}
                                        )
                                except asyncio.QueueFull:
                                    # Fallback to blocking put if queue is full (normal when audio arrives faster than processing)
                                    logger.warning(f"⚠️ Audio queue full ({audio_input_queue.qsize()}/{audio_input_queue.maxsize}), using blocking put")
                                    await audio_input_queue.put((audio_bytes, is_final))
                                    logger.debug(f"✅ Audio chunk queued (blocking): {len(audio_bytes)} bytes, final={is_final}, queue_size={audio_input_queue.qsize()}")
                                    
                                    # DEBUG: Log queue state after blocking put
                                    if audio_debugger:
                                        audio_debugger.save_queue_state(
                                            queue_size=audio_input_queue.qsize(),
                                            queue_maxsize=audio_input_queue.maxsize,
                                            metadata={"chunk_index": input_chunk_counter, "was_blocking": True}
                                        )
                            except Exception as e:
                                logger.error(f"❌ Error processing audio: {e}", exc_info=True)
                                if audio_debugger:
                                    audio_debugger.log_event("audio_error", f"Error processing audio: {e}", {"error_type": type(e).__name__})
                        else:
                            logger.warning("⚠️ Received audio message but audio_base64 is empty")
                            if audio_debugger:
                                audio_debugger.log_event("audio_warning", "Received audio message but audio_base64 is empty")
                    
                    elif msg_type == "audio_final":
                        # CRITICAL FIX: Signal that final audio chunk was sent (for binary messages)
                        # Send a special marker to trigger processing of accumulated audio
                        logger.info(f"📤 Received audio_final signal - marking last chunk as final")
                        try:
                            # Use (None, True) as a special marker to process accumulated audio
                            audio_input_queue.put_nowait((None, True))
                            logger.info(f"✅ Final signal queued, queue_size={audio_input_queue.qsize()}")
                        except asyncio.QueueFull:
                            await audio_input_queue.put((None, True))
                            logger.info(f"✅ Final signal queued (blocking), queue_size={audio_input_queue.qsize()}")
                    
                    elif msg_type == "start_speaking":
                        # PyAudio mode: User started speaking - log for debugging
                        logger.info(f"🎤 User started speaking (PyAudio mode) - session: {session_id}")
                        # In PyAudio mode, audio is already streaming, just log the event
                        if audio_debugger:
                            audio_debugger.log_event("user_started_speaking", "User pressed microphone button")
                    
                    elif msg_type == "stop_speaking":
                        # PyAudio mode: User stopped speaking - signal end of audio stream
                        logger.info(f"🛑 User stopped speaking (PyAudio mode) - session: {session_id}")
                        # Signal the Gemini Live session to send audio_stream_end
                        # Note: user_stopped_speaking_event is set in the outer scope when session is ready
                        if user_stopped_speaking_event is not None:
                            logger.info(f"🔔 Setting user_stopped_speaking_event (id: {id(user_stopped_speaking_event)}) to trigger audio_stream_end")
                            
                            # CRITICAL FIX: Try to send audio_stream_end IMMEDIATELY via callback if available
                            # This bypasses the monitor task delay
                            if send_audio_stream_end_callback:
                                try:
                                    logger.info("🚀 Sending audio_stream_end IMMEDIATELY via callback (bypassing monitor delay)...")
                                    await send_audio_stream_end_callback()
                                    logger.info("✅ audio_stream_end sent immediately via callback")
                                    # Mark that audio_stream_end was sent (for timeout tracking)
                                    response_received_flag["received"] = False  # Reset to wait for response
                                except Exception as callback_err:
                                    logger.warning(f"⚠️ Failed to send via callback, will use event: {callback_err}")
                            
                            # Also set the event for the monitor task (backup method)
                            # CRITICAL: This is the primary method - the monitor task will send audio_stream_end
                            logger.info(f"🔔 About to set user_stopped_speaking_event (id: {id(user_stopped_speaking_event)})")
                            logger.info(f"🔔 Event current state before setting: is_set={user_stopped_speaking_event.is_set()}")
                            user_stopped_speaking_event.set()
                            logger.info(f"✅ Event set, is_set={user_stopped_speaking_event.is_set()}")
                            logger.info(f"⏳ Monitor task should detect event and send audio_stream_end within 0.1s...")
                            logger.info(f"⏳ If no 'audio_stream_end sent' log appears within 1s, monitor task may not be running")
                            
                            # CRITICAL FIX: Start timeout task to ensure completion is sent even if no response
                            # Cancel any existing timeout task
                            if stop_speaking_timeout_task:
                                stop_speaking_timeout_task.cancel()
                            
                            # Reset the flags to indicate we're waiting for a response
                            response_received_flag["received"] = False
                            completion_sent_flag["sent"] = False  # Reset completion flag for new interaction
                            
                            # Create timeout task that will send completion if no response within 60 seconds
                            # Increased to 60 seconds to give Gemini more time to respond
                            async def timeout_handler():
                                try:
                                    await asyncio.sleep(60.0)  # Wait 60 seconds for response (increased from 20)
                                    # Check if we received any response
                                    if not response_received_flag["received"]:
                                        # No response received - send completion to clear frontend status
                                        # Only send if not already sent
                                        if not completion_sent_flag["sent"]:
                                            logger.warning(f"⚠️ No response received after stop_speaking (60s timeout) - sending completion to clear status")
                                            await manager.send_personal_message({
                                                "type": "complete",
                                                "response": "",
                                                "full_response": "",
                                                "session_id": session_id,
                                                "total_audio_chunks": 0,
                                                "note": "No response received from server. Please try again.",
                                                "timeout": True  # Flag to indicate this is a timeout completion
                                            }, websocket)
                                            completion_sent_flag["sent"] = True
                                            logger.info(f"✅ Sent timeout completion message to clear processing status")
                                        else:
                                            logger.info(f"ℹ️ Completion already sent, skipping duplicate")
                                except asyncio.CancelledError:
                                    logger.info("✅ Timeout task cancelled - response was received")
                                except Exception as timeout_err:
                                    logger.warning(f"⚠️ Error in timeout handler: {timeout_err}")
                            
                            stop_speaking_timeout_task = asyncio.create_task(timeout_handler())
                            logger.info(f"✅ Started timeout task to ensure completion is sent if no response")
                        else:
                            logger.warning("⚠️ user_stopped_speaking_event not available yet - session may not be ready")
                        if audio_debugger:
                            audio_debugger.log_event("user_stopped_speaking", "User released microphone button")
                    
                except json.JSONDecodeError as e:
                    logger.warning(f"Invalid JSON received: {e}")
                except Exception as e:
                    logger.error(f"❌ Error processing text message: {e}", exc_info=True)
            
            # Handle binary messages (raw audio)
            # OPTIMIZED: Binary messages are faster (no base64 decode overhead)
            elif "bytes" in data:
                audio_bytes = data["bytes"]
                
                # DEBUG: Save raw input audio
                if audio_debugger:
                    input_chunk_counter += 1
                    audio_debugger.save_input_raw(
                        audio_bytes=audio_bytes,
                        chunk_index=input_chunk_counter,
                        metadata={
                            "is_final": False,
                            "source": "binary_message",
                            "queue_size_before": audio_input_queue.qsize()
                        },
                        format="webm"
                    )
                    audio_debugger.log_event(
                        "audio_received_binary",
                        f"Received binary audio chunk #{input_chunk_counter}",
                        {
                            "chunk_index": input_chunk_counter,
                            "size_bytes": len(audio_bytes),
                            "queue_size": audio_input_queue.qsize()
                        }
                    )
                
                logger.debug(f"📤 Received binary audio: {len(audio_bytes)} bytes, queue_size={audio_input_queue.qsize()}")
                # OPTIMIZED: Non-blocking queue put for binary audio (lowest latency path)
                try:
                    audio_input_queue.put_nowait((audio_bytes, False))
                    logger.debug(f"✅ Binary audio chunk queued (non-blocking): {len(audio_bytes)} bytes, new_queue_size={audio_input_queue.qsize()}")
                    
                    # DEBUG: Log queue state
                    if audio_debugger:
                        audio_debugger.save_queue_state(
                            queue_size=audio_input_queue.qsize(),
                            queue_maxsize=audio_input_queue.maxsize,
                            metadata={"chunk_index": input_chunk_counter, "source": "binary"}
                        )
                except asyncio.QueueFull:
                    # Fallback to blocking put if queue is full (normal when audio arrives faster than processing)
                    logger.warning(f"⚠️ Audio queue full ({audio_input_queue.qsize()}/{audio_input_queue.maxsize}), using blocking put")
                    await audio_input_queue.put((audio_bytes, False))
                    logger.debug(f"✅ Binary audio chunk queued (blocking): {len(audio_bytes)} bytes, queue_size={audio_input_queue.qsize()}")
                    
                    # DEBUG: Log queue state after blocking put
                    if audio_debugger:
                        audio_debugger.save_queue_state(
                            queue_size=audio_input_queue.qsize(),
                            queue_maxsize=audio_input_queue.maxsize,
                            metadata={"chunk_index": input_chunk_counter, "was_blocking": True, "source": "binary"}
                        )
            
            # Additional check: Try to find bytes in other possible keys
            else:
                # Try alternative keys for binary data
                for key in ["bytes", "data", "body"]:
                    if key in data and isinstance(data[key], bytes):
                        audio_bytes = data[key]
                        logger.info(f"📤 Found audio bytes under key '{key}': {len(audio_bytes)} bytes")
                        try:
                            audio_input_queue.put_nowait((audio_bytes, False))
                            logger.info(f"✅ Audio chunk queued from key '{key}': {len(audio_bytes)} bytes, new_queue_size={audio_input_queue.qsize()}")
                        except asyncio.QueueFull:
                            await audio_input_queue.put((audio_bytes, False))
                            logger.info(f"✅ Audio chunk queued (blocking) from key '{key}': {len(audio_bytes)} bytes")
                        break
                else:
                    # No binary data found - log warning
                    logger.warning(f"⚠️ Received WebSocket message with unknown format: keys={list(data.keys()) if isinstance(data, dict) else 'not_dict'}")
    
    except WebSocketDisconnect:
        logger.warning(f"⚠️ Speech-to-speech WebSocket client disconnected")
        
        # CRITICAL FIX: Try to send completion message before disconnecting
        # This ensures the frontend gets notified even if the connection is closing
        try:
            # chunk_counter and full_response_text are now in outer scope, accessible here
            if chunk_counter == 0 and not full_response_text:
                # No messages were processed - send empty completion
                logger.warning(f"⚠️ No messages processed before disconnect - attempting to send completion")
                try:
                    await manager.send_personal_message({
                        "type": "complete",
                        "response": "",
                        "full_response": "",
                        "session_id": session_id,
                        "total_audio_chunks": 0,
                        "note": "Connection closed before response"
                    }, websocket)
                    logger.info(f"✅ Sent completion message before disconnect")
                except Exception as send_err:
                    logger.warning(f"⚠️ Could not send completion before disconnect: {send_err}")
        except Exception as completion_err:
            logger.warning(f"⚠️ Error trying to send completion before disconnect: {completion_err}")
        
        # DEBUG: Log disconnection
        if audio_debugger:
            audio_debugger.log_event("websocket_disconnect", "WebSocket disconnected")
            audio_debugger.save_session_summary({
                "input_chunks_received": input_chunk_counter if 'input_chunk_counter' in locals() else 0,
                "output_chunks_sent": chunk_counter if 'chunk_counter' in locals() else 0,
                "final_queue_size": audio_input_queue.qsize(),
                "disconnect_reason": "WebSocketDisconnect"
            })
        
        if live_session_task:
            live_session_task.cancel()
        manager.disconnect(websocket)
    except Exception as e:
        logger.error(f"❌ Speech-to-speech WebSocket error: {e}", exc_info=True)
        logger.error(f"❌ Error type: {type(e).__name__}")
        import traceback
        logger.error(f"❌ Full traceback:\n{traceback.format_exc()}")
        
        # DEBUG: Log error
        if audio_debugger:
            audio_debugger.log_event("error", f"WebSocket error: {e}", {
                "error_type": type(e).__name__,
                "error_message": str(e)
            })
            audio_debugger.save_session_summary({
                "input_chunks_received": input_chunk_counter if 'input_chunk_counter' in locals() else 0,
                "output_chunks_sent": chunk_counter if 'chunk_counter' in locals() else 0,
                "final_queue_size": audio_input_queue.qsize(),
                "error": str(e),
                "error_type": type(e).__name__
            })
        
        if live_session_task:
            try:
                live_session_task.cancel()
            except:
                pass
        try:
            manager.disconnect(websocket)
        except:
            pass

