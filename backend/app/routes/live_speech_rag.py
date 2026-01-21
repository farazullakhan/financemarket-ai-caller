"""
Bidirectional Streaming (Live) Speech-to-Speech with RAG Integration
Uses Vertex AI Live API with RAG context for intelligent responses
"""
from fastapi import WebSocket, WebSocketDisconnect
from fastapi.routing import APIRouter
import logging
import asyncio
from google import genai
from app.config import settings
from app.rag.retrieval import RAGRetriever
import os
import json

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

router = APIRouter()

# Initialize Google GenAI client
_client = None
_rag_retriever = None

def get_client():
    """Get or create the Google GenAI client with Vertex AI"""
    global _client
    if _client is None:
        # Get credentials path
        credentials_path = settings.GOOGLE_APPLICATION_CREDENTIALS
        if credentials_path and not os.path.isabs(credentials_path):
            credentials_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                credentials_path
            )
        
        # Set credentials environment variable if service account file exists
        if credentials_path and os.path.exists(credentials_path):
            os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = credentials_path
            logger.info(f"✅ Using service account credentials: {credentials_path}")
        else:
            logger.warning(f"⚠️ Service account credentials not found at: {credentials_path}")
        
        # Initialize client with Vertex AI (required for Live API)
        project_id = settings.GEMINI_LIVE_PROJECT_ID or settings.GOOGLE_CLOUD_PROJECT_ID or "voice-v2-team"
        location = settings.GEMINI_LIVE_LOCATION or "us-central1"
        
        _client = genai.Client(vertexai=True, project=project_id, location=location)
        logger.info(f"✅ Initialized Gemini Live client with Vertex AI (project: {project_id}, location: {location})")
    return _client

def get_rag_retriever():
    """Get or create the RAG retriever"""
    global _rag_retriever
    if _rag_retriever is None:
        _rag_retriever = RAGRetriever()
    return _rag_retriever


@router.websocket("/ws/live-speech-rag")
async def live_speech_rag_websocket(websocket: WebSocket):
    """
    Bidirectional streaming speech-to-speech with RAG integration.
    
    Receives:
    - Binary PCM audio chunks (16kHz, mono, 16-bit Int16) from client
    - Text messages for control and conversation history
    
    Sends:
    - Binary PCM audio chunks (from Gemini) to client
    - Control messages (e.g., {"type": "interrupted"} for barge-in)
    - Text transcripts for display
    """
    await websocket.accept()
    logger.info("✅ Live Speech RAG WebSocket connection accepted")
    
    client = get_client()
    rag_retriever = get_rag_retriever()
    
    # Use Vertex AI Live API model
    model = settings.GEMINI_LIVE_MODEL or "gemini-live-2.5-flash-native-audio"
    logger.info(f"📝 Using Vertex AI Live API model: {model} (with RAG)")
    
    # Import RAG tool for function calling
    import sys
    backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)
    from rag_tool import search_knowledge_base, SEARCH_KNOWLEDGE_BASE_SCHEMA
    
    # Config with function calling for automatic RAG
    config = {
        "response_modalities": ["AUDIO"],  # Direct audio output
        "tools": [{
            "function_declarations": [{
                "name": SEARCH_KNOWLEDGE_BASE_SCHEMA["name"],
                "description": SEARCH_KNOWLEDGE_BASE_SCHEMA["description"],
                "parameters_json_schema": SEARCH_KNOWLEDGE_BASE_SCHEMA["parameters"]
            }]
        }]
    }
    
    # Conversation history for context
    conversation_history = []
    
    try:
        async with client.aio.live.connect(model=model, config=config) as session:
            logger.info("✅ Gemini Live session connected (with RAG)")
            
            # Keepalive task to prevent session timeout
            async def send_keepalive():
                """Send keepalive silence chunks to prevent session timeout"""
                import struct
                import time
                
                # Create silence chunk (16-bit PCM, 16kHz, mono)
                silence_duration_ms = 50  # 50ms of silence
                sample_rate = 16000
                num_samples = int(sample_rate * silence_duration_ms / 1000)
                silence_chunk = struct.pack(f'<{num_samples}h', *([0] * num_samples))
                
                last_keepalive_time = time.time()
                keepalive_interval = 0.05  # Send every 50ms
                
                while True:
                    try:
                        current_time = time.time()
                        # Only send if enough time has passed
                        if current_time - last_keepalive_time >= keepalive_interval:
                            # Check if session is still alive
                            if hasattr(session, '_closed') and session._closed:
                                logger.debug("Session closed, stopping keepalive")
                                break
                            
                            # Send silence chunk as keepalive
                            await session.send_realtime_input(
                                media=genai.types.Blob(
                                    data=silence_chunk,
                                    mime_type='audio/pcm;rate=16000;channels=1'
                                )
                            )
                            last_keepalive_time = current_time
                        
                        # Small sleep to avoid busy waiting
                        await asyncio.sleep(0.01)  # 10ms
                        
                    except Exception as e:
                        error_str = str(e).lower()
                        if "closed" in error_str or "1011" in error_str or "timeout" in error_str:
                            logger.debug(f"Session closed/timeout, stopping keepalive: {e}")
                            break
                        # For other errors, log but continue
                        logger.debug(f"Keepalive error (non-critical): {e}")
                        await asyncio.sleep(0.05)  # Wait a bit before retrying
            
            # Task to handle messages from client (both binary and text)
            async def handle_client_messages():
                """Handle both binary audio and text control messages from client"""
                nonlocal conversation_history
                
                try:
                    while True:
                        # Receive message (can be text or bytes)
                        message = await websocket.receive()
                        
                        if message.get("type") == "websocket.receive":
                            if "bytes" in message:
                                # Binary PCM audio data - send directly to Gemini Live API
                                # Gemini will automatically transcribe and call RAG function if needed
                                data = message["bytes"]
                                
                                # Send audio to Gemini Live API (it will auto-transcribe and use RAG)
                                try:
                                    # Check if session is still alive before sending
                                    if not hasattr(session, '_closed') or not session._closed:
                                        await session.send_realtime_input(
                                            media=genai.types.Blob(
                                                data=data,
                                                mime_type='audio/pcm;rate=16000;channels=1'
                                            )
                                        )
                                        # Only log occasionally to avoid spam
                                        if not hasattr(handle_client_messages, '_last_log_time'):
                                            handle_client_messages._last_log_time = 0
                                        import time
                                        now = time.time()
                                        if now - handle_client_messages._last_log_time > 5.0:  # Log every 5 seconds
                                            logger.debug(f"📤 Streaming audio to Gemini...")
                                            handle_client_messages._last_log_time = now
                                    else:
                                        logger.warning("⚠️ Session is closed, cannot send audio")
                                        break
                                except Exception as e:
                                    # Check if it's a connection error
                                    error_str = str(e)
                                    if "keepalive" in error_str.lower() or "timeout" in error_str.lower() or "1011" in error_str or "closed" in error_str.lower():
                                        logger.warning(f"⚠️ Session issue while sending audio: {e}")
                                        # Don't break immediately - let forward_gemini_to_client handle it
                                        # Just log and continue trying
                                    else:
                                        logger.warning(f"⚠️ Error sending audio: {e}")
                            
                            elif "text" in message:
                                # Text control message
                                try:
                                    msg = json.loads(message["text"])
                                    msg_type = msg.get("type")
                                    
                                    if msg_type == "start":
                                        logger.info("▶️ Start signal received")
                                    
                                    elif msg_type == "stop":
                                        logger.info("⏹️ Stop signal received")
                                    
                                    elif msg_type == "conversation_history":
                                        # Update conversation history
                                        conversation_history = msg.get("history", [])
                                        logger.info(f"📚 Updated conversation history: {len(conversation_history)} messages")
                                    
                                    elif msg_type == "ping":
                                        await websocket.send_json({"type": "pong"})
                                        
                                except json.JSONDecodeError:
                                    logger.warning(f"Invalid JSON message: {message.get('text')}")
                        
                except WebSocketDisconnect:
                    logger.info("⚠️ WebSocket disconnected, stopping client message handler")
                except Exception as e:
                    logger.error(f"❌ Error handling client messages: {e}", exc_info=True)
            
            async def process_with_rag(user_text, history):
                """Process user query with RAG context and enhance the response"""
                nonlocal conversation_history
                
                try:
                    if not user_text:
                        logger.warning("⚠️ No user text provided for RAG processing")
                        return
                    
                    # Update conversation history first
                    conversation_history.append({
                        "role": "user",
                        "content": user_text
                    })
                    
                    # Retrieve RAG context
                    logger.info(f"🔍 Retrieving RAG context for: {user_text[:50]}...")
                    retrieved_docs = rag_retriever.retrieve_context(
                        query=user_text,
                        category=None  # Can be specified in message
                    )
                    
                    # Build enhanced query with RAG context
                    enhanced_query = user_text
                    if retrieved_docs:
                        context = rag_retriever.format_context_for_llm(retrieved_docs)
                        logger.info(f"📚 Retrieved {len(retrieved_docs)} relevant documents")
                        
                        # Build enhanced query with RAG context
                        enhanced_query = f"Context: {context}\n\nUser Question: {user_text}"
                        
                        # Send RAG context info to client
                        await websocket.send_json({
                            "type": "rag_context",
                            "documents_count": len(retrieved_docs),
                            "context_preview": context[:200] + "..." if len(context) > 200 else context
                        })
                    else:
                        logger.info("⚠️ No RAG context found - using query without enhancement")
                    
                    # Add conversation history context
                    if conversation_history and len(conversation_history) > 1:
                        history_text = "\n\nPrevious conversation:\n"
                        for msg in conversation_history[-5:-1]:  # Last 5 messages (excluding current)
                            role = "User" if msg.get("role") == "user" else "Assistant"
                            content = msg.get('content', '')
                            history_text += f"{role}: {content}\n"
                        enhanced_query = history_text + "\n" + enhanced_query
                    
                    # Send enhanced query to session (this will trigger response)
                    # Note: Gemini Live API handles responses automatically, but we can send context
                    # For now, the audio streaming handles responses, so we just log
                    logger.info(f"✅ Processed query with RAG context (query length: {len(user_text)}, enhanced: {len(enhanced_query)})")
                    
                    # The response will come through the forward_gemini_to_client task
                    # We've already sent the audio, so Gemini will respond based on the transcription
                    # The RAG context enhancement happens in the system prompt or we can inject it
                    
                except Exception as e:
                    logger.error(f"❌ Error processing with RAG: {e}", exc_info=True)
            
            # Task to forward responses from Gemini to client and handle function calls
            async def forward_gemini_to_client():
                """Forward audio chunks and events from Gemini Live API to WebSocket"""
                nonlocal conversation_history
                
                try:
                    # Use session.receive() to get messages
                    # This is a continuous stream - keep receiving until session closes
                    message_count = 0
                    async for message in session.receive():
                        message_count += 1
                        # Log message type for debugging (first few messages and important ones)
                        message_type = type(message).__name__
                        if message_count <= 5 or hasattr(message, 'tool_call') or hasattr(message, 'data') or hasattr(message, 'audio'):
                            logger.info(f"📨 Message #{message_count}: type={message_type}, has_tool_call={hasattr(message, 'tool_call')}, has_data={hasattr(message, 'data')}, has_audio={hasattr(message, 'audio')}")
                        # Extract audio bytes if available
                        audio_bytes = None
                        text_chunk = None
                        
                        # Check message type and extract content
                        try:
                            # Handle function calls (RAG will be called automatically)
                            # Check for tool_call in message
                            if hasattr(message, 'tool_call') and message.tool_call:
                                if hasattr(message.tool_call, 'function_calls') and message.tool_call.function_calls:
                                    for func_call in message.tool_call.function_calls:
                                        function_name = func_call.name if hasattr(func_call, 'name') else None
                                        function_args = func_call.args if hasattr(func_call, 'args') else {}
                                        function_id = func_call.id if hasattr(func_call, 'id') else None
                                        
                                        if function_name == "search_knowledge_base":
                                            # Execute RAG function
                                            query = function_args.get("query", "")
                                            logger.info(f"🔍 RAG function called with query: {query}")
                                            
                                            # Call the RAG function
                                            result = search_knowledge_base(query)
                                            
                                            # Send function response back to Gemini
                                            from google.genai import types
                                            try:
                                                # Use the correct API format for function responses
                                                # Try send_tool_response first (preferred method)
                                                tool_response_sent = False
                                                
                                                if hasattr(session, 'send_tool_response'):
                                                    try:
                                                        await session.send_tool_response(
                                                            function_responses=types.FunctionResponse(
                                                                name=function_name,
                                                                response={"result": result},
                                                                id=function_id
                                                            )
                                                        )
                                                        tool_response_sent = True
                                                        logger.info(f"✅ RAG: Tool response sent via send_tool_response (result length: {len(result)})")
                                                    except Exception as send_err:
                                                        logger.warning(f"⚠️ send_tool_response failed: {send_err}, trying alternative")
                                                
                                                # Fallback to send_client_content with tool_response
                                                if not tool_response_sent and hasattr(session, 'send_client_content'):
                                                    try:
                                                        await session.send_client_content(
                                                            tool_response=types.FunctionResponse(
                                                                name=function_name,
                                                                response={"result": result},
                                                                id=function_id
                                                            )
                                                        )
                                                        tool_response_sent = True
                                                        logger.info(f"✅ RAG: Tool response sent via send_client_content (fallback)")
                                                    except Exception as send_err2:
                                                        logger.error(f"❌ send_client_content also failed: {send_err2}")
                                                
                                                if not tool_response_sent:
                                                    logger.error("❌ Failed to send function response - no working method")
                                                
                                                # Notify client about RAG retrieval
                                                try:
                                                    await websocket.send_json({
                                                        "type": "rag_context",
                                                        "query": query,
                                                        "documents_count": 1 if result and "No relevant" not in result else 0,
                                                        "context_preview": result[:200] + "..." if len(result) > 200 else result
                                                    })
                                                except Exception as e:
                                                    logger.warning(f"⚠️ Error sending RAG context to client: {e}")
                                                
                                                # Continue to process response - don't break, wait for audio
                                                logger.info("⏳ Waiting for audio response after RAG...")
                                                
                                            except Exception as e:
                                                logger.error(f"❌ Error sending function response: {e}", exc_info=True)
                                                # Continue anyway - try to get response
                            
                            # Try to get audio data (response audio) - check multiple formats
                            # Format 1: message.data (most common in Live API)
                            if hasattr(message, 'data') and message.data:
                                if isinstance(message.data, bytes):
                                    audio_bytes = message.data
                                    logger.debug(f"📥 Found audio in message.data: {len(audio_bytes)} bytes")
                            
                            # Format 2: message.audio
                            if not audio_bytes and hasattr(message, 'audio') and message.audio:
                                if isinstance(message.audio, bytes):
                                    audio_bytes = message.audio
                                elif hasattr(message.audio, 'data'):
                                    audio_bytes = message.audio.data
                                logger.debug(f"📥 Found audio in message.audio: {len(audio_bytes) if audio_bytes else 0} bytes")
                            
                            # Format 3: message.server_content.model_turn.parts
                            if not audio_bytes and hasattr(message, 'server_content') and message.server_content:
                                if hasattr(message.server_content, 'model_turn') and message.server_content.model_turn:
                                    if hasattr(message.server_content.model_turn, 'parts'):
                                        for part in message.server_content.model_turn.parts:
                                            if hasattr(part, 'inline_data') and part.inline_data:
                                                if hasattr(part.inline_data, 'data'):
                                                    audio_bytes = part.inline_data.data
                                                    logger.debug(f"📥 Found audio in server_content: {len(audio_bytes)} bytes")
                            
                            # Format 4: message.parts
                            if not audio_bytes and hasattr(message, 'parts'):
                                for part in message.parts:
                                    if hasattr(part, 'inline_data') and part.inline_data:
                                        if hasattr(part.inline_data, 'data'):
                                            audio_bytes = part.inline_data.data
                                            logger.debug(f"📥 Found audio in parts: {len(audio_bytes)} bytes")
                            
                            # Try to get text content (response text)
                            if hasattr(message, 'text') and message.text:
                                text_chunk = message.text
                            elif hasattr(message, 'content'):
                                content = message.content
                                if isinstance(content, str):
                                    text_chunk = content
                                elif hasattr(content, 'text'):
                                    text_chunk = content.text
                            
                            # Also check for parts (common in genai responses)
                            if hasattr(message, 'parts'):
                                for part in message.parts:
                                    if hasattr(part, 'text') and part.text:
                                        text_chunk = (text_chunk or "") + part.text
                            
                            # Send audio chunk if available
                            if audio_bytes:
                                try:
                                    await websocket.send_bytes(audio_bytes)
                                    logger.info(f"📥 Sent {len(audio_bytes)} bytes of audio to client")
                                except Exception as e:
                                    logger.error(f"❌ Error sending audio to client: {e}")
                            
                            # Send text chunk if available
                            if text_chunk:
                                await websocket.send_json({
                                    "type": "text",
                                    "text": text_chunk
                                })
                                
                                # Accumulate text for conversation history
                                if not hasattr(forward_gemini_to_client, '_current_response'):
                                    forward_gemini_to_client._current_response = ""
                                forward_gemini_to_client._current_response += text_chunk
                            
                            # Handle interruption events (for barge-in)
                            if hasattr(message, 'interrupted') and message.interrupted:
                                await websocket.send_json({
                                    "type": "interrupted",
                                    "message": "Response interrupted by user input"
                                })
                                logger.info("⚠️ Interruption detected, sent to client")
                            
                            # Handle message completion
                            if hasattr(message, 'done') and message.done:
                                # Save assistant response to conversation history
                                if hasattr(forward_gemini_to_client, '_current_response'):
                                    if forward_gemini_to_client._current_response:
                                        conversation_history.append({
                                            "role": "assistant",
                                            "content": forward_gemini_to_client._current_response
                                        })
                                        logger.info(f"💾 Saved assistant response to history ({len(conversation_history)} messages)")
                                    forward_gemini_to_client._current_response = ""
                            
                            # Handle errors
                            if hasattr(message, 'error') and message.error:
                                await websocket.send_json({
                                    "type": "error",
                                    "error": str(message.error)
                                })
                                logger.error(f"❌ Gemini error: {message.error}")
                                
                        except Exception as e:
                            logger.debug(f"Error extracting message content: {e}")
                            
                except WebSocketDisconnect:
                    logger.info("⚠️ WebSocket disconnected, stopping Gemini forward")
                except Exception as e:
                    error_str = str(e)
                    # Check if it's a session timeout/close error
                    if "keepalive" in error_str.lower() or "timeout" in error_str.lower() or "1011" in error_str:
                        logger.warning(f"⚠️ Session timeout in forward_gemini_to_client: {e}")
                        # Try to notify client
                        try:
                            await websocket.send_json({
                                "type": "error",
                                "error": "Session timeout - the response may be incomplete"
                            })
                        except:
                            pass
                    else:
                        logger.error(f"❌ Error forwarding Gemini to client: {e}", exc_info=True)
            
            # Run all tasks concurrently (including keepalive)
            try:
                await asyncio.gather(
                    handle_client_messages(),
                    forward_gemini_to_client(),
                    send_keepalive(),  # Add keepalive to prevent timeout
                    return_exceptions=True
                )
            except Exception as e:
                logger.error(f"❌ Error in Live Speech RAG session: {e}", exc_info=True)
                
    except WebSocketDisconnect:
        logger.info("⚠️ WebSocket disconnected")
    except Exception as e:
        logger.error(f"❌ Live Speech RAG WebSocket error: {e}", exc_info=True)
        try:
            await websocket.send_json({
                "type": "error",
                "error": f"Connection error: {str(e)}"
            })
        except:
            pass
    finally:
        try:
            await websocket.close()
        except:
            pass
        logger.info("🔌 Live Speech RAG WebSocket closed")

