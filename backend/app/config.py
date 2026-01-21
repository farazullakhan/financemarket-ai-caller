import os
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional

class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra='ignore', case_sensitive=True, env_file='.env')
    # API Settings
    API_V1_STR: str = "/api/v1"
    PROJECT_NAME: str = "Apollo Hospital Chatbot"
    
    # Gemini/Google AI Settings
    GEMINI_API_KEY: Optional[str] = None
    GEMINI_MODEL: str = "gemini-2.0-flash"  # Text model
    # Gemini Live API Settings (Native Audio Streaming)
    USE_GEMINI_LIVE: bool = True  # Use Gemini Live API for native audio streaming
    GEMINI_LIVE_MODEL: str = "gemini-live-2.5-flash-native-audio"  # Vertex AI Live API model (NOT standard API models)
    GEMINI_LIVE_PROJECT_ID: Optional[str] = "voice-v2-team"  # Google Cloud project ID for Vertex AI
    GEMINI_LIVE_LOCATION: str = "us-central1"  # Location for Vertex AI
    
    # ADK (Agent Development Kit) Settings
    GOOGLE_GENAI_USE_VERTEXAI: Optional[str] = None  # Set to 'TRUE' or 'FALSE' for ADK (usually set programmatically)
    DEMO_AGENT_MODEL: Optional[str] = None  # Model name for ADK demo (optional, falls back to GEMINI_LIVE_MODEL)
    
    # Gemini-TTS models for audio generation (Cloud TTS API) - Fallback when Live API is disabled
    # Model: gemini-2.5-flash-tts - Optimized for low latency, controllable, single- and multi-speaker TTS
    # Supports expressiveness through text formatting: [slow], [fast], [extremely fast], [firm], [friendly], etc.
    GEMINI_TTS_MODEL: str = "gemini-2.5-flash-preview-tts"  # Native audio preview model for better streaming
    GEMINI_TTS_VOICE: str = "Kore"  # Default voice - see Google Cloud TTS docs for available voices
    GEMINI_TTS_LANGUAGE: str = "en-US"  # Language code (supports 24 languages)
    GEMINI_TTS_AUDIO_FORMAT: str = "MP3"  # Options: MP3, LINEAR16, OGG_OPUS, PCM, ALAW, MULAW
    TEMPERATURE: float = 0.3
    ENABLE_VOICE_RESPONSE: bool = True  # Enable voice responses
    USE_GEMINI_TTS: bool = True  # Use Gemini-TTS (Cloud TTS API), fallback to gTTS
    
    # Google Cloud Credentials (for Vertex AI and Gemini TTS)
    GOOGLE_CLOUD_PROJECT_ID: Optional[str] = "voice-v2-team"  # From service account JSON
    GOOGLE_APPLICATION_CREDENTIALS: Optional[str] = "voice-v2-team-841111b3c905.json"  # Path to service account JSON
    
    # Langfuse Settings (LLM Observability)
    LANGFUSE_PUBLIC_KEY: Optional[str] = None
    LANGFUSE_SECRET_KEY: Optional[str] = None
    LANGFUSE_HOST: str = "https://cloud.langfuse.com"  # Langfuse cloud or self-hosted URL
    ENABLE_LANGFUSE: bool = False  # Enable Langfuse logging/observability
    
    # Intent Classification (disabled - using simple keyword-based detection instead)
    USE_INTENT_CLASSIFICATION: bool = False  # Disabled - using simple keyword-based intent detection
    INTENT_MODEL_NAME: str = "facebook/bart-large-mnli"  # Not used when disabled
    
    
    # Safety & Compliance
    ENABLE_SAFETY_CHECKS: bool = True
    MEDICAL_DISCLAIMER: str = "⚠️ **Disclaimer**: This information is for general guidance only and does not constitute medical advice, diagnosis, or treatment. Please consult a qualified healthcare provider for personalized medical care."
    
    # Multilingual
    SUPPORTED_LANGUAGES: list = ["en", "hi", "mr", "gu"]
    DEFAULT_LANGUAGE: str = "en"
    
    # MCP Integration
    MCP_API_BASE_URL: str = "http://test.admin.financemarket.ae/api"
    HMS_API_URL: Optional[str] = None
    HMS_API_KEY: Optional[str] = None
    LAB_SYSTEM_API_URL: Optional[str] = None
    PHARMACY_API_URL: Optional[str] = None
    
    # Emergency
    EMERGENCY_HOTLINE: str = "+91-XXXXX-XXXXX"
    EMERGENCY_ESCALATION_ENABLED: bool = True
    
    # MindsDB Settings
    MINDSDB_HOST: Optional[str] = None
    MINDSDB_PORT: Optional[int] = None
    MINDSDB_USER: Optional[str] = None
    MINDSDB_PASSWORD: Optional[str] = None
    MINDSDB_DATABASE: Optional[str] = None

settings = Settings()

