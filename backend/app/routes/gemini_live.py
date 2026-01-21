"""
Native Gemini Live API WebSocket Route
Uses google-genai SDK with client.aio.live.connect for native audio streaming
"""
from fastapi import WebSocket, WebSocketDisconnect
from fastapi.routing import APIRouter
import logging
import asyncio
from google import genai
from app.config import settings
import os

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

router = APIRouter()

# Initialize Google GenAI client
_client = None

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
        # CRITICAL: Must use vertexai=True for Live API to work
        project_id = settings.GEMINI_LIVE_PROJECT_ID or settings.GOOGLE_CLOUD_PROJECT_ID or "voice-v2-team"
        location = settings.GEMINI_LIVE_LOCATION or "us-central1"
        
        _client = genai.Client(vertexai=True, project=project_id, location=location)
        logger.info(f"✅ Initialized Gemini Live client with Vertex AI (project: {project_id}, location: {location})")
    return _client


@router.websocket("/ws/gemini-live")
async def gemini_live_websocket(websocket: WebSocket):
    """
    WebSocket endpoint for native Gemini Live API with native audio streaming.
    
    Receives:
    - Binary PCM audio chunks (16kHz, mono, 16-bit Int16) from client
    - Text messages for control (e.g., {"type": "start", "type": "stop"})
    
    Sends:
    - Binary PCM audio chunks (from Gemini) to client
    - Control messages (e.g., {"type": "interrupted"} for barge-in)
    """
    await websocket.accept()
    logger.info("✅ Gemini Live WebSocket connection accepted")
    
    client = get_client()
    # Use Vertex AI Live API model (NOT the standard API models)
    # Vertex AI Live API requires specific model names like gemini-live-2.5-flash-native-audio
    model = settings.GEMINI_LIVE_MODEL or "gemini-live-2.5-flash-native-audio"
    logger.info(f"📝 Using Vertex AI Live API model: {model} (via Vertex AI)")
    
    # This is the "secret sauce" for native speech-to-speech
    # Use dict config format (matches existing codebase pattern)
    # Note: For Vertex AI Live API, voice names may differ or may not be supported
    # Start with minimal config (no voice specified) to use default voice
    config = {
        "response_modalities": ["AUDIO"]  # Direct audio output, no text delay
        # Removed voice_config - let Vertex AI use default voice
        # If you need a specific voice, check Vertex AI documentation for valid names
        # Common voices for Vertex AI: may need to check current documentation
    }
    
    try:
        async with client.aio.live.connect(model=model, config=config) as session:
            logger.info("✅ Gemini Live session connected")
            
            # Task to handle messages from client (both binary and text)
            async def handle_client_messages():
                """Handle both binary audio and text control messages from client"""
                try:
                    while True:
                        # Receive message (can be text or bytes)
                        message = await websocket.receive()
                        
                        if message.get("type") == "websocket.receive":
                            if "bytes" in message:
                                # Binary PCM audio data (16-bit Int16, 16kHz, mono) - forward to Gemini
                                data = message["bytes"]
                                # Send as realtime input (audio blob)
                                # Note: Gemini Live API may accept PCM or may need WebM/Opus
                                # For native streaming, try PCM first, fallback to other methods if needed
                                try:
                                    await session.send_realtime_input(
                                        media=genai.types.Blob(
                                            data=data,
                                            mime_type='audio/pcm'  # PCM format
                                        )
                                    )
                                    logger.debug(f"📤 Sent {len(data)} bytes to Gemini (PCM)")
                                except Exception as e:
                                    logger.warning(f"⚠️ PCM send failed, trying alternative: {e}")
                                    # If PCM fails, the client may need to send WebM/Opus instead
                                    # For now, log the error but continue
                                    logger.debug(f"Audio send error details: {type(e).__name__}: {e}")
                            elif "text" in message:
                                # Text control message
                                import json
                                try:
                                    msg = json.loads(message["text"])
                                    msg_type = msg.get("type")
                                    
                                    if msg_type == "start":
                                        logger.info("▶️ Start signal received")
                                    elif msg_type == "stop":
                                        logger.info("⏹️ Stop signal received")
                                        break
                                    elif msg_type == "ping":
                                        await websocket.send_json({"type": "pong"})
                                except json.JSONDecodeError:
                                    logger.warning(f"Invalid JSON message: {message.get('text')}")
                        
                except WebSocketDisconnect:
                    logger.info("⚠️ WebSocket disconnected, stopping client message handler")
                except Exception as e:
                    logger.error(f"❌ Error handling client messages: {e}", exc_info=True)
            
            # Task to forward responses from Gemini to client
            async def forward_gemini_to_client():
                """Forward audio chunks and events from Gemini Live API to WebSocket"""
                try:
                    # Use session.receive() to get messages (matches existing pattern)
                    async for message in session.receive():
                        # Extract audio bytes if available
                        audio_bytes = None
                        text_chunk = None
                        
                        # Check message type and extract content
                        try:
                            # Try to get audio data
                            if hasattr(message, 'audio') and message.audio:
                                if isinstance(message.audio, bytes):
                                    audio_bytes = message.audio
                                elif hasattr(message.audio, 'data'):
                                    audio_bytes = message.audio.data
                            
                            # Try to get text content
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
                                    if hasattr(part, 'inline_data') and part.inline_data and hasattr(part.inline_data, 'data'):
                                        audio_bytes = part.inline_data.data
                            
                            # Send audio chunk if available
                            if audio_bytes:
                                await websocket.send_bytes(audio_bytes)
                                logger.debug(f"📥 Sent {len(audio_bytes)} bytes to client")
                            
                            # Send text chunk if available
                            if text_chunk:
                                await websocket.send_json({
                                    "type": "text",
                                    "text": text_chunk
                                })
                            
                            # Handle interruption events (for barge-in)
                            if hasattr(message, 'interrupted') and message.interrupted:
                                await websocket.send_json({
                                    "type": "interrupted",
                                    "message": "Response interrupted by user input"
                                })
                                logger.info("⚠️ Interruption detected, sent to client")
                            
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
                    logger.error(f"❌ Error forwarding Gemini to client: {e}", exc_info=True)
            
            # Run all tasks concurrently
            try:
                await asyncio.gather(
                    handle_client_messages(),
                    forward_gemini_to_client(),
                    return_exceptions=True
                )
            except Exception as e:
                logger.error(f"❌ Error in Gemini Live session: {e}", exc_info=True)
                
    except WebSocketDisconnect:
        logger.info("⚠️ WebSocket disconnected")
    except Exception as e:
        logger.error(f"❌ Gemini Live WebSocket error: {e}", exc_info=True)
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
        logger.info("🔌 Gemini Live WebSocket closed")

