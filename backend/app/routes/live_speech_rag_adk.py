"""Bidirectional Streaming Speech-to-Speech with RAG using ADK (Agent Development Kit).

Based on the working pattern from bidi-demo, this implements proper ADK bidirectional
streaming with session management, RAG tool integration, and native audio support.
"""

import asyncio
import json
import logging
import warnings
import base64
import io
from concurrent.futures import ThreadPoolExecutor

from fastapi import WebSocket, WebSocketDisconnect
from fastapi.routing import APIRouter
from google.adk.agents.live_request_queue import LiveRequestQueue
from google.adk.agents.run_config import RunConfig, StreamingMode
from google.genai import types
from pydub import AudioSegment

from app.config import settings

# Configure logging first (before any logger usage)
logging.basicConfig(
    level=logging.INFO,  # Use INFO to see important messages
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)  # Ensure this logger shows INFO messages

# Import ADK components directly - avoid circular import with app.main
# Initialize these components here instead of importing from main.py
runner = None
session_service = None
APP_NAME = "hospital-chatbot"
agent = None

def _initialize_adk_components():
    """Initialize ADK components directly to avoid circular import issues"""
    global runner, session_service, APP_NAME, agent
    try:
        from google.adk.runners import Runner
        from google.adk.sessions import InMemorySessionService
        from app.agents.rag_agent import agent as rag_agent
        
        # Initialize components directly (same as in main.py)
        APP_NAME = "hospital-chatbot"
        session_service = InMemorySessionService()
        agent = rag_agent
        runner = Runner(app_name=APP_NAME, agent=agent, session_service=session_service)
        
        logger.info("✅ ADK components initialized in route module")
        return True
    except (ImportError, AttributeError, NameError) as e:
        logger.debug(f"Could not initialize ADK components: {e}")
        return False

# Try to initialize immediately, but don't fail if it doesn't work
_initialize_adk_components()

# Suppress Pydantic serialization warnings
warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")

router = APIRouter()

# Thread pool for audio conversion (CPU-intensive, run in separate thread)
_audio_converter_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="audio_conv")

# Buffer for accumulating WebM chunks (WebM needs complete frames to decode)
_webm_buffer = {}  # key: session_id, value: list of chunks

def convert_webm_to_pcm(audio_bytes: bytes, session_id: str, is_final: bool = False) -> bytes:
    """Convert WebM/Opus audio to PCM (16kHz, 16-bit, mono) for ADK
    
    WebM/Opus chunks from MediaRecorder are incomplete - we need to buffer them
    and convert when we have enough data or when recording stops.
    """
    global _webm_buffer
    
    # Buffer chunks until we have enough data or it's the final chunk
    if session_id not in _webm_buffer:
        _webm_buffer[session_id] = []
    
    _webm_buffer[session_id].append(audio_bytes)
    
    # Only convert if we have enough buffered data (>= 2KB) or it's final
    total_buffered = sum(len(chunk) for chunk in _webm_buffer[session_id])
    
    if not is_final and total_buffered < 2048:  # Wait for at least 2KB
        logger.debug(f"Buffering WebM chunk: {len(audio_bytes)} bytes (total: {total_buffered} bytes)")
        return None  # Return None to skip this chunk, will convert when buffered enough
    
    # Combine all buffered chunks
    combined_audio = b''.join(_webm_buffer[session_id])
    _webm_buffer[session_id] = []  # Clear buffer after combining
    
    try:
        # Load WebM/Opus audio from combined chunks
        audio = AudioSegment.from_file(io.BytesIO(combined_audio), format="webm")
        
        # Convert to PCM: 16kHz, mono, 16-bit
        audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
        
        # Export as raw PCM
        pcm_buffer = io.BytesIO()
        audio.export(pcm_buffer, format="raw", codec=None)
        pcm_data = pcm_buffer.getvalue()
        
        logger.info(f"✅ Converted {len(combined_audio)} bytes WebM to {len(pcm_data)} bytes PCM")
        return pcm_data
    except Exception as e:
        logger.warning(f"⚠️ Error converting buffered WebM audio: {e}")
        # Clear buffer on error to prevent accumulation
        _webm_buffer[session_id] = []
        return None

# Check if ADK components are available
ADK_AVAILABLE = False

def _check_adk_available():
    """Check if ADK is available, trying to import if needed"""
    global ADK_AVAILABLE, runner, session_service, agent
    try:
        # Try to import if not already imported
        if runner is None or session_service is None or agent is None:
            _import_adk_components()
        
        # Check if all required components are available
        if runner is not None and session_service is not None and agent is not None:
            ADK_AVAILABLE = True
            logger.info("✅ ADK Runner, SessionService, and Agent available")
            return True
        else:
            logger.warning(f"⚠️ ADK components not fully initialized: runner={runner is not None}, session_service={session_service is not None}, agent={agent is not None}")
            ADK_AVAILABLE = False
            return False
    except Exception as e:
        logger.warning(f"⚠️ ADK not available: {e}", exc_info=True)
        ADK_AVAILABLE = False
        return False

# Initial check
_check_adk_available()


@router.websocket("/ws/live-speech-rag-adk")
async def websocket_endpoint(
    websocket: WebSocket,
    proactivity: bool = False,
    affective_dialog: bool = False,
) -> None:
    """WebSocket endpoint for bidirectional streaming with ADK and RAG."""
    
    # Generate session/user IDs since they are no longer in path
    import uuid
    user_id = str(uuid.uuid4())
    session_id = str(uuid.uuid4())

    # Always accept the connection first
    try:
        await websocket.accept()
        logger.debug("WebSocket connection accepted")
    except Exception as e:
        logger.error(f"Failed to accept WebSocket connection: {e}", exc_info=True)
        return
    
    # Re-check ADK availability (in case it wasn't initialized when module loaded)
    if not _check_adk_available():
        try:
            await websocket.send_json({
                "type": "error",
                "error": "ADK is not available. Check server logs for initialization errors."
            })
            await websocket.close()
        except:
            pass
        return
    
    if runner is None or session_service is None or agent is None:
        try:
            await websocket.send_json({
                "type": "error",
                "error": "ADK components not initialized. Check server logs."
            })
            await websocket.close()
        except:
            pass
        return

    logger.debug(
        f"WebSocket connection request: user_id={user_id}, session_id={session_id}, "
        f"proactivity={proactivity}, affective_dialog={affective_dialog}"
    )
    logger.debug("WebSocket connection accepted")

    # ========================================
    # Phase 2: Session Initialization (once per streaming session)
    # ========================================

    # Automatically determine response modality based on model architecture
    # Native audio models (containing "native-audio" in name)
    # ONLY support AUDIO response modality.
    # Half-cascade models support both TEXT and AUDIO,
    # we default to TEXT for better performance.
    model_name = agent.model
    is_native_audio = "native-audio" in model_name.lower()

    if is_native_audio:
        # Native audio models require AUDIO response modality
        # with audio transcription
        response_modalities = ["AUDIO"]

        # Build RunConfig with optional proactivity and affective dialog
        # These features are only supported on native audio models
        run_config = RunConfig(
            streaming_mode=StreamingMode.BIDI,
            response_modalities=response_modalities,
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            session_resumption=types.SessionResumptionConfig(),
            proactivity=(
                types.ProactivityConfig(proactive_audio=True) if proactivity else None
            ),
            enable_affective_dialog=affective_dialog if affective_dialog else None,
        )
        logger.debug(
            f"Native audio model detected: {model_name}, "
            f"using AUDIO response modality, "
            f"proactivity={proactivity}, affective_dialog={affective_dialog}"
        )
    else:
        # Half-cascade models support TEXT response modality
        # for faster performance
        response_modalities = ["TEXT"]
        run_config = RunConfig(
            streaming_mode=StreamingMode.BIDI,
            response_modalities=response_modalities,
            input_audio_transcription=None,
            output_audio_transcription=None,
            session_resumption=types.SessionResumptionConfig(),
        )
        logger.debug(
            f"Half-cascade model detected: {model_name}, "
            "using TEXT response modality"
        )
        # Warn if user tried to enable native-audio-only features
        if proactivity or affective_dialog:
            logger.warning(
                f"Proactivity and affective dialog are only supported on native "
                f"audio models. Current model: {model_name}. "
                f"These settings will be ignored."
            )
    logger.debug(f"RunConfig created: {run_config}")

    # Get or create session (handles both new sessions and reconnections)
    session = await session_service.get_session(
        app_name=APP_NAME, user_id=user_id, session_id=session_id
    )
    if not session:
        await session_service.create_session(
            app_name=APP_NAME, user_id=user_id, session_id=session_id
        )

    live_request_queue = LiveRequestQueue()

    # ========================================
    # Phase 3: Active Session (concurrent bidirectional communication)
    # ========================================

    async def upstream_task() -> None:
        """Receives messages from WebSocket and sends to LiveRequestQueue."""
        logger.debug("upstream_task started")
        try:
            while True:
                try:
                    # Receive message from WebSocket (text or binary)
                    message = await websocket.receive()
                except (WebSocketDisconnect, RuntimeError) as e:
                    # Handle disconnect or runtime errors (e.g., during server reload)
                    if isinstance(e, RuntimeError) and "disconnect" in str(e).lower():
                        logger.debug("WebSocket disconnected in upstream_task (RuntimeError)")
                    else:
                        logger.debug("WebSocket disconnected in upstream_task")
                    break

                # Handle binary frames (audio data)
                # ADK expects PCM audio (16kHz, 16-bit, mono) directly from AudioWorklet
                if "bytes" in message:
                    audio_data = message["bytes"]
                    logger.debug(f"🎤 Received binary audio chunk: {len(audio_data)} bytes")
                    
                    # Send PCM directly to ADK (no conversion needed - frontend uses AudioWorklet)
                    audio_blob = types.Blob(
                        mime_type="audio/pcm;rate=16000", data=audio_data
                    )
                    live_request_queue.send_realtime(audio_blob)
                    logger.debug(f"✅ Sent {len(audio_data)} bytes PCM audio to LiveRequestQueue")

                # Handle text frames (JSON messages)
                elif "text" in message:
                    text_data = message["text"]
                    logger.debug(f"Received text message: {text_data[:100]}...")

                    try:
                        json_message = json.loads(text_data)

                        # Extract text from JSON and send to LiveRequestQueue
                        if json_message.get("type") == "text":
                            logger.debug(f"Sending text content: {json_message['text']}")
                            content = types.Content(
                                parts=[types.Part(text=json_message["text"])]
                            )
                            live_request_queue.send_content(content)

                        # Handle image data
                        elif json_message.get("type") == "image":
                            logger.debug("Received image data")

                            # Decode base64 image data
                            image_data = base64.b64decode(json_message["data"])
                            mime_type = json_message.get("mimeType", "image/jpeg")

                            logger.debug(
                                f"Sending image: {len(image_data)} bytes, "
                                f"type: {mime_type}"
                            )

                            # Send image as blob
                            image_blob = types.Blob(mime_type=mime_type, data=image_data)
                            live_request_queue.send_realtime(image_blob)
                    except json.JSONDecodeError as e:
                        logger.warning(f"Invalid JSON message: {e}")

        except WebSocketDisconnect:
            logger.debug("WebSocket disconnected in upstream_task")
        except RuntimeError as e:
            # Handle RuntimeError during server reload or disconnect
            if "disconnect" in str(e).lower():
                logger.debug("WebSocket disconnected in upstream_task (RuntimeError)")
            else:
                logger.error(f"RuntimeError in upstream_task: {e}", exc_info=True)
        except Exception as e:
            logger.error(f"Error in upstream_task: {e}", exc_info=True)

    async def downstream_task() -> None:
        """Receives Events from run_live() and sends to WebSocket."""
        logger.info("=" * 60)
        logger.info("📥 DOWNSTREAM TASK STARTED")
        logger.info(f"   User ID: {user_id}")
        logger.info(f"   Session ID: {session_id}")
        logger.info(f"   Model: {agent.model if agent else 'unknown'}")
        logger.info("=" * 60)
        
        event_count = 0
        try:
            logger.info("🔄 Calling runner.run_live()...")
            logger.info(f"   Runner: {runner}")
            logger.info(f"   RunConfig: {run_config}")
            
            async for event in runner.run_live(
                user_id=user_id,
                session_id=session_id,
                live_request_queue=live_request_queue,
                run_config=run_config,
            ):
                event_count += 1
                event_type = getattr(event, 'type', 'unknown')
                event_json = event.model_dump_json(exclude_none=True, by_alias=True)
                logger.info(f"📨 [EVENT #{event_count}] Type: {event_type}, Size: {len(event_json)} bytes")
                
                # Log first 200 chars of event for debugging
                if event_count == 1:
                    logger.info(f"   First event preview: {event_json[:200]}...")
                
                try:
                    await websocket.send_text(event_json)
                    logger.info(f"✅ Sent event #{event_count} to client")
                except Exception as send_error:
                    logger.error(f"❌ Error sending event to client: {send_error}", exc_info=True)
        except WebSocketDisconnect:
            logger.info("⚠️ WebSocket disconnected in downstream_task")
        except Exception as e:
            logger.error(f"❌ Error in downstream_task: {e}", exc_info=True)
            import traceback
            logger.error(f"Full traceback:\n{traceback.format_exc()}")
        finally:
            logger.info("=" * 60)
            logger.info(f"📥 DOWNSTREAM TASK COMPLETED")
            logger.info(f"   Total events received: {event_count}")
            logger.info("=" * 60)

    # Run both tasks concurrently
    # Exceptions from either task will propagate and cancel the other task
    try:
        logger.info("🚀 Starting concurrent tasks: upstream_task and downstream_task")
        logger.info("📤 Upstream task will receive audio from client")
        logger.info("📥 Downstream task will receive events from ADK and send to client")
        await asyncio.gather(upstream_task(), downstream_task(), return_exceptions=True)
        logger.info("✅ Both tasks completed")
    except WebSocketDisconnect:
        logger.debug("Client disconnected normally")
    except Exception as e:
        logger.error(f"Unexpected error in streaming tasks: {e}", exc_info=True)
    finally:
        # ========================================
        # Phase 4: Session Termination
        # ========================================

        # Always close the queue, even if exceptions occurred
        logger.debug("Closing live_request_queue")
        live_request_queue.close()
