"""Bidirectional Streaming Speech-to-Speech for Multi-Agent System (BankBazaar).

Identical to live_speech_rag_adk.py but creates specific BankBazaar agents (Qualifier, Closer, etc.)
based on the `agent_id` path parameter.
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
from app.agents.multi_agent_config import get_agent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Global Session Service (shared across all agents)
session_service = None
APP_NAME = "bankbazaar-voice-agents"

def _initialize_session_service():
    """Initialize only the session service, shared by all agents."""
    global session_service, APP_NAME
    try:
        from google.adk.sessions import InMemorySessionService
        APP_NAME = "bankbazaar-voice-agents"
        session_service = InMemorySessionService()
        logger.info("✅ ADK Session Service initialized for Multi-Agent system")
        return True
    except (ImportError, AttributeError, NameError) as e:
        logger.debug(f"Could not initialize ADK Session Service: {e}")
        return False

# Initialize immediately
_initialize_session_service()

# Suppress Pydantic serialization warnings
warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")

router = APIRouter()

@router.websocket("/ws/agents/{agent_id}")
async def websocket_endpoint(
    websocket: WebSocket,
    agent_id: str,
    proactivity: bool = False,
    affective_dialog: bool = False,
) -> None:
    """WebSocket endpoint for specialized BankBazaar agents."""
    
    # Generate session/user IDs since they are no longer in path
    import uuid
    user_id = str(uuid.uuid4())
    session_id = str(uuid.uuid4())

    
    # 1. Accept Connection
    try:
        await websocket.accept()
        logger.info(f"🔌 Agent WebSocket connected: agent={agent_id}, user={user_id}")
    except Exception as e:
        logger.error(f"Failed to accept WebSocket connection: {e}", exc_info=True)
        return
    
    # 2. Validate & Load Agent
    agent = get_agent(agent_id)
    if not agent:
        error_msg = f"❌ Invalid Agent ID: {agent_id}"
        logger.error(error_msg)
        try:
            await websocket.send_json({"type": "error", "error": error_msg})
            await websocket.close()
        except:
            pass
        return
        
    logger.info(f"🤖 Loaded Agent: {agent.name} (Model: {agent.model})")

    # 3. Create Runner for this specific agent (Scoped to this connection)
    from google.adk.runners import Runner
    
    if session_service is None:
        _initialize_session_service()
        if session_service is None:
             await websocket.close(code=1011, reason="ADK Service Unavailable")
             return

    # Create a runner specifically for this agent instance
    current_runner = Runner(app_name=APP_NAME, agent=agent, session_service=session_service)

    # ========================================
    # Phase 2: Session Initialization
    # ========================================

    # Force native audio for all BankBazaar agents as they use Gemini Live
    is_native_audio = True # Forcing BIDI Audio mode

    if is_native_audio:
        response_modalities = ["AUDIO"]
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
    else:
        response_modalities = ["TEXT"]
        run_config = RunConfig(
            streaming_mode=StreamingMode.BIDI,
            response_modalities=response_modalities,
            input_audio_transcription=None,
            output_audio_transcription=None,
            session_resumption=types.SessionResumptionConfig(),
        )

    # Get or create session
    session = await session_service.get_session(
        app_name=APP_NAME, user_id=user_id, session_id=session_id
    )
    if not session:
        await session_service.create_session(
            app_name=APP_NAME, user_id=user_id, session_id=session_id
        )

    # Send session_started message to match speech_to_speech.py protocol
    await websocket.send_json({
        "type": "session_started",
        "session_id": session_id
    })

    live_request_queue = LiveRequestQueue()

    # ========================================
    # Phase 3: Active Session Tasks
    # ========================================

    async def upstream_task() -> None:
        """Receives messages from WebSocket and sends to LiveRequestQueue."""
        try:
            while True:
                try:
                    message = await websocket.receive()
                except (WebSocketDisconnect, RuntimeError):
                    break

                if "bytes" in message:
                    audio_data = message["bytes"]
                    audio_blob = types.Blob(
                        mime_type="audio/pcm;rate=16000", data=audio_data
                    )
                    live_request_queue.send_realtime(audio_blob)

                elif "text" in message:
                    text_data = message["text"]
                    try:
                        json_message = json.loads(text_data)
                        msg_type = json_message.get("type")

                        if msg_type == "text":
                            content = types.Content(
                                parts=[types.Part(text=json_message["text"])]
                            )
                            live_request_queue.send_content(content)
                        
                        elif msg_type == "audio":
                            # Handle base64 audio
                            audio_base64 = json_message.get("audio_base64")
                            if audio_base64:
                                audio_data = base64.b64decode(audio_base64)
                                audio_blob = types.Blob(
                                    mime_type="audio/pcm;rate=16000", data=audio_data
                                )
                                live_request_queue.send_realtime(audio_blob)
                    except json.JSONDecodeError:
                        pass

        except Exception as e:
            logger.error(f"Error in upstream_task: {e}", exc_info=True)

    async def downstream_task() -> None:
        """Receives Events from runner.run_live() and sends to WebSocket."""
        chunk_sequence = 0
        event_count = 0
        
        try:
            async for event in current_runner.run_live(
                user_id=user_id,
                session_id=session_id,
                live_request_queue=live_request_queue,
                run_config=run_config,
            ):
                event_count += 1
                
                # Helper function to safely get attributes
                def get_attr(obj, attr, default=None):
                    try:
                        return getattr(obj, attr, default)
                    except:
                        return default

                # Enhanced logging for first few events
                if event_count <= 5:
                    logger.info(f"📦 Event #{event_count}: {type(event).__name__}")
                    
                    # Log ALL attributes of the event
                    all_attrs = [attr for attr in dir(event) if not attr.startswith('_')]
                    logger.info(f"   Attributes: {all_attrs[:20]}")
                    
                    # Check common fields
                    for field in ['server_content', 'content', 'tool_call', 'tool_response', 'turn_complete', 
                                  'output_transcription', 'input_transcription', 'partial']:
                        val = get_attr(event, field)
                        if val is not None:
                            logger.info(f"   ✅ Has {field}: {type(val).__name__}")
                            
                            # If it's content, inspect it
                            if field == 'content':
                                parts = get_attr(val, 'parts', [])
                                logger.info(f"      content.parts: {len(parts)} items")
                                for i, part in enumerate(parts[:2]):
                                    inline = get_attr(part, 'inline_data') or get_attr(part, 'inlineData')
                                    if inline:
                                        mime = get_attr(inline, 'mime_type', '') or get_attr(inline, 'mimeType', '')
                                        data_len = len(get_attr(inline, 'data', b''))
                                        logger.info(f"         Part {i}: inline_data, mime={mime}, data_len={data_len}")
                                    text = get_attr(part, 'text')
                                    if text:
                                        logger.info(f"         Part {i}: text={text[:50]}...")
                    
                    # Try to get server_content
                    sc = get_attr(event, 'server_content')
                    if sc:
                        logger.info(f"   ✅ Has server_content")
                        mt = get_attr(sc, 'model_turn')
                        if mt:
                            logger.info(f"   ✅ Has model_turn")
                            parts = get_attr(mt, 'parts', [])
                            logger.info(f"   ✅ Has {len(parts)} parts")
                            for i, part in enumerate(parts[:2]):  # Log first 2 parts
                                # Check for inline_data
                                inline = get_attr(part, 'inline_data') or get_attr(part, 'inlineData')
                                if inline:
                                    mime = get_attr(inline, 'mime_type', '') or get_attr(inline, 'mimeType', '')
                                    logger.info(f"      Part {i}: inline_data with mime={mime}")
                                # Check for text
                                text = get_attr(part, 'text')
                                if text:
                                    logger.info(f"      Part {i}: text={text[:50]}...")

                # Send the raw event for the client to handle
                # This is the cleanest way and prevents duplication
                try:
                    event_json = event.model_dump_json(exclude_none=True, by_alias=True)
                    await websocket.send_text(event_json)
                    logger.debug(f"📤 Sent raw event #{event_count}")
                except Exception as send_error:
                    logger.error(f"Error sending event: {send_error}")

        except Exception as e:
            logger.error(f"Error in downstream_task: {e}", exc_info=True)

    # Run tasks
    try:
        await asyncio.gather(upstream_task(), downstream_task(), return_exceptions=True)
    except WebSocketDisconnect:
        logger.debug("Client disconnected")
    finally:
        live_request_queue.close()
