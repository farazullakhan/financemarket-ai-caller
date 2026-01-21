from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from app.config import settings
from app.routes import chat, websocket, stt_tts, speech_to_speech, gemini_live, live_speech_rag, agent_routes  # stt_tts included but STT endpoints disabled

# Check if ADK is available
ADK_AVAILABLE = False
try:
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    ADK_AVAILABLE = True
except ImportError:
    ADK_AVAILABLE = False

# Import ADK route - always try to import, route will handle ADK availability
live_speech_rag_adk = None
try:
    from app.routes import live_speech_rag_adk
except (ImportError, Exception) as e:
    # Module import failed, will check before using
    live_speech_rag_adk = None
    logger.debug(f"ADK route module import failed: {e}")
import logging
import os
import warnings

# OPTIMIZED: Reduce logging verbosity - only show ERROR and above for most libraries
logging.basicConfig(level=logging.ERROR, format='%(levelname)s:%(name)s:%(message)s')

# Suppress Python warnings from pydub about ffmpeg
warnings.filterwarnings("ignore", category=RuntimeWarning, module="pydub")
warnings.filterwarnings("ignore", message=".*ffmpeg.*", category=RuntimeWarning)

# Set specific loggers to ERROR to reduce noise (only show errors, not info/warnings)
logging.getLogger("httpx").setLevel(logging.ERROR)
logging.getLogger("httpcore").setLevel(logging.ERROR)
logging.getLogger("google_genai").setLevel(logging.ERROR)
logging.getLogger("google.genai").setLevel(logging.ERROR)
logging.getLogger("google_genai.models").setLevel(logging.ERROR)  # Suppress AFC messages
logging.getLogger("app.rag.mindsdb_store").setLevel(logging.ERROR)
logging.getLogger("mindsdb").setLevel(logging.ERROR)
# transformers removed - intent classification disabled
logging.getLogger("pydub").setLevel(logging.ERROR)  # Suppress ffmpeg warnings
logging.getLogger("uvicorn.access").setLevel(logging.ERROR)  # Suppress access logs
logging.getLogger("uvicorn").setLevel(logging.WARNING)  # Only show warnings/errors for uvicorn

# Keep our app logs at WARNING (only show warnings and errors, not info)
logger = logging.getLogger(__name__)
logger.setLevel(logging.WARNING)
logging.getLogger("app").setLevel(logging.WARNING)

app = FastAPI(
    title=settings.PROJECT_NAME,
    description="Hospital Chatbot powered by RAG + MCP using Gemini",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ========================================
# ADK Application Initialization (once at startup)
# ========================================
APP_NAME = "hospital-chatbot"
session_service = None
runner = None

try:
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from app.agents.rag_agent import agent
    
    # Define session service
    session_service = InMemorySessionService()
    
    # Define runner with agent
    runner = Runner(app_name=APP_NAME, agent=agent, session_service=session_service)
    
    logger.info("✅ ADK Runner and SessionService initialized")
except ImportError as e:
    logger.debug(f"ADK not available for initialization: {e}")
    session_service = None
    runner = None

# Include routers
app.include_router(chat.router, prefix=settings.API_V1_STR, tags=["chat"])
app.include_router(websocket.router, prefix=settings.API_V1_STR, tags=["websocket"])
app.include_router(stt_tts.router, prefix=settings.API_V1_STR, tags=["stt-tts"])
app.include_router(speech_to_speech.router, prefix=settings.API_V1_STR, tags=["speech-to-speech"])
app.include_router(gemini_live.router, prefix=settings.API_V1_STR, tags=["gemini-live"])
app.include_router(live_speech_rag.router, prefix=settings.API_V1_STR, tags=["live-speech-rag"])
app.include_router(agent_routes.router, prefix=settings.API_V1_STR, tags=["agents"])
# Always register ADK route if module was imported (route handles ADK availability check)
if live_speech_rag_adk is not None:
    app.include_router(live_speech_rag_adk.router, prefix=settings.API_V1_STR, tags=["live-speech-rag-adk"])
    logger.info("✅ ADK route registered")
else:
    logger.warning("⚠️ ADK route not registered - module import failed")

# Serve static files (HTML/JS/CSS frontend)
# Calculate UI path: from backend/app/main.py -> backend -> project root -> ui
# __file__ is at: backend/app/main.py
# Go up 2 levels to get to project root, then into ui
backend_dir = os.path.dirname(os.path.dirname(__file__))  # backend/
project_root = os.path.dirname(backend_dir)  # project root (voice-assistant/)
ui_path = os.path.join(project_root, "ui")
ui_path = os.path.abspath(ui_path)  # Get absolute path
index_path = os.path.join(ui_path, "index.html")

# UI path logging disabled for cleaner output

# Mount static files for CSS/JS
if os.path.exists(ui_path):
    try:
        app.mount("/static", StaticFiles(directory=ui_path), name="static")
    except Exception as e:
        logger.warning(f"Could not mount static files: {e}")

# Serve UI files from root (so HTML can reference them directly)
@app.get("/")
async def root():
    """Serve the main HTML page"""
    if os.path.exists(index_path):
        return FileResponse(index_path)
    else:
        logger.warning(f"❌ Index file not found at: {index_path}")
        return {
            "message": "Apollo Hospital Chatbot API",
            "version": "1.0.0",
            "status": "operational",
            "llm": "Gemini",
            "database": "MindsDB",
            "note": f"UI files not found. Expected at: {index_path}"
        }

@app.get("/styles.css")
async def serve_css():
    """Serve CSS file"""
    css_path = os.path.join(ui_path, "styles.css")
    if os.path.exists(css_path):
        return FileResponse(css_path, media_type="text/css")
    raise HTTPException(status_code=404, detail="CSS file not found")

@app.get("/app.js")
async def serve_js():
    """Serve JavaScript file"""
    js_path = os.path.join(ui_path, "app.js")
    if os.path.exists(js_path):
        return FileResponse(js_path, media_type="application/javascript")
    raise HTTPException(status_code=404, detail="JavaScript file not found")

@app.get("/speech")
async def serve_speech():
    """Serve the speech-to-speech HTML page"""
    speech_path = os.path.join(ui_path, "speech.html")
    if os.path.exists(speech_path):
        return FileResponse(speech_path)
    raise HTTPException(status_code=404, detail="Speech page not found")

@app.get("/speech-app.js")
async def serve_speech_js():
    """Serve speech JavaScript file with cache busting"""
    js_path = os.path.join(ui_path, "speech-app.js")
    if os.path.exists(js_path):
        from fastapi.responses import Response
        with open(js_path, 'r', encoding='utf-8') as f:
            content = f.read()
        return Response(
            content=content,
            media_type="application/javascript",
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Pragma": "no-cache",
                "Expires": "0",
                "X-Content-Type-Options": "nosniff"
            }
        )
    raise HTTPException(status_code=404, detail="Speech JavaScript file not found")

@app.get("/speech-styles.css")
async def serve_speech_css():
    """Serve speech CSS file"""
    css_path = os.path.join(ui_path, "speech-styles.css")
    if os.path.exists(css_path):
        return FileResponse(css_path, media_type="text/css")
    raise HTTPException(status_code=404, detail="Speech CSS file not found")

@app.get("/audio-recorder.js")
async def serve_audio_recorder():
    """Serve audio-recorder.js module"""
    js_path = os.path.join(ui_path, "audio-recorder.js")
    if os.path.exists(js_path):
        return FileResponse(js_path, media_type="application/javascript")
    raise HTTPException(status_code=404, detail="audio-recorder.js not found")

@app.get("/audio-player.js")
async def serve_audio_player():
    """Serve audio-player.js module"""
    js_path = os.path.join(ui_path, "audio-player.js")
    if os.path.exists(js_path):
        return FileResponse(js_path, media_type="application/javascript")
    raise HTTPException(status_code=404, detail="audio-player.js not found")

@app.get("/worklets/{filename}")
async def serve_worklet(filename: str):
    """Serve AudioWorklet processor files"""
    worklet_path = os.path.join(ui_path, "worklets", filename)
    if os.path.exists(worklet_path):
        return FileResponse(worklet_path, media_type="application/javascript")
    raise HTTPException(status_code=404, detail=f"Worklet {filename} not found")

@app.get("/agent/qualifier")
async def serve_qualifier():
    """Serve Qualifier Agent UI"""
    path = os.path.join(ui_path, "qualifier.html")
    if os.path.exists(path):
        return FileResponse(path)
    raise HTTPException(status_code=404, detail="Qualifier UI not found")

@app.get("/agent/closer")
async def serve_closer():
    """Serve Closer Agent UI"""
    path = os.path.join(ui_path, "closer.html")
    if os.path.exists(path):
        return FileResponse(path)
    raise HTTPException(status_code=404, detail="Closer UI not found")

@app.get("/agent/advocate")
async def serve_advocate():
    """Serve Advocate Agent UI"""
    path = os.path.join(ui_path, "advocate.html")
    if os.path.exists(path):
        return FileResponse(path)
    raise HTTPException(status_code=404, detail="Advocate UI not found")

@app.get("/agent/sentinel")
async def serve_sentinel():
    """Serve Sentinel Agent UI"""
    path = os.path.join(ui_path, "sentinel.html")
    if os.path.exists(path):
        return FileResponse(path)
    raise HTTPException(status_code=404, detail="Sentinel UI not found")

@app.get("/multi-agent-app.js")
async def serve_multi_agent_js():
    """Serve multi-agent JS"""
    path = os.path.join(ui_path, "multi-agent-app.js")
    if os.path.exists(path):
        return FileResponse(path, media_type="application/javascript")
    raise HTTPException(status_code=404, detail="Multi-agent JS not found")

@app.get("/api")
async def api_info():
    """API information endpoint"""
    return {
        "message": "Apollo Hospital Chatbot API",
        "version": "1.0.0",
        "status": "operational",
        "llm": "Gemini",
        "database": "MindsDB",
        "endpoints": {
            "chat": "/api/v1/chat",
            "websocket": "/api/v1/ws/chat",
            "speech_to_speech": "/api/v1/ws/speech-to-speech",
            "gemini_live": "/api/v1/ws/gemini-live",
            "health": "/health"
        }
    }

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error(f"Global exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"}
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

