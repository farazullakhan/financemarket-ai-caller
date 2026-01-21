"""
Separate TTS (Text-to-Speech) Service
Uses Vertex AI credentials (not API keys) to avoid authentication errors
Does not affect speech-to-speech functionality
"""
import os
import logging
from typing import Optional
from app.config import settings
import io

logger = logging.getLogger(__name__)

class TTSService:
    """Text-to-Speech service using Vertex AI (with gTTS fallback)"""
    
    def __init__(self):
        self._tts_client = None
        self._tts_model = settings.GEMINI_TTS_MODEL or "gemini-2.0-flash-exp"
        self._tts_voice = settings.GEMINI_TTS_VOICE or "Aoede"
        self._initialized = False
    
    def _initialize_tts_client(self):
        """Initialize Gemini TTS client with Vertex AI credentials only"""
        if self._initialized:
            return self._tts_client is not None
        
        self._initialized = True
        
        try:
            # Only use Vertex AI (OAuth2 credentials), not API keys
            credentials_path = settings.GOOGLE_APPLICATION_CREDENTIALS
            if credentials_path and not os.path.isabs(credentials_path):
                credentials_path = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                    credentials_path
                )
            
            if not credentials_path or not os.path.exists(credentials_path):
                logger.warning("⚠️ No Vertex AI credentials found for TTS - will use gTTS fallback only")
                logger.warning("   Set GOOGLE_APPLICATION_CREDENTIALS to use Gemini TTS")
                return False
            
            # Set credentials environment variable
            os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = credentials_path
            
            # Get project and location from settings
            project_id = settings.GEMINI_LIVE_PROJECT_ID or settings.GOOGLE_CLOUD_PROJECT_ID
            location = settings.GEMINI_LIVE_LOCATION or "us-central1"
            
            if not project_id:
                logger.warning("⚠️ No project ID configured for TTS - will use gTTS fallback only")
                return False
            
            # Import Vertex AI TTS
            try:
                from google.cloud import texttospeech
                
                # Initialize Vertex AI TTS client
                self._tts_client = texttospeech.TextToSpeechClient()
                logger.info(f"✅ TTS client initialized with Vertex AI (project: {project_id}, location: {location})")
                return True
            except ImportError:
                logger.warning("⚠️ google-cloud-texttospeech not installed - will use gTTS fallback only")
                return False
                
        except Exception as e:
            logger.error(f"❌ Failed to initialize TTS client: {type(e).__name__}: {e}")
            return False
    
    def _generate_with_vertex_tts(self, text: str) -> Optional[bytes]:
        """Generate audio using Vertex AI TTS"""
        if not self._initialize_tts_client() or not self._tts_client:
            return None
        
        try:
            from google.cloud import texttospeech
            
            # Clean text
            clean_text = text.strip()
            if len(clean_text) < 3:
                logger.warning("⚠️ Text too short for TTS")
                return None
            
            # Configure synthesis input
            synthesis_input = texttospeech.SynthesisInput(text=clean_text)
            
            # Configure voice
            voice = texttospeech.VoiceSelectionParams(
                language_code="en-US",
                name=f"en-US-{self._tts_voice}-Neural2" if self._tts_voice else "en-US-Neural2-A",
            )
            
            # Configure audio encoding
            audio_config = texttospeech.AudioConfig(
                audio_encoding=texttospeech.AudioEncoding.MP3,
                speaking_rate=1.0,
                pitch=0.0,
            )
            
            # Generate speech
            response = self._tts_client.synthesize_speech(
                input=synthesis_input,
                voice=voice,
                audio_config=audio_config
            )
            
            if response.audio_content:
                logger.info(f"✅ Vertex AI TTS successful - generated {len(response.audio_content)} bytes")
                return response.audio_content
            else:
                logger.warning("⚠️ No audio content in Vertex AI TTS response")
                return None
                
        except Exception as e:
            error_type = type(e).__name__
            error_str = str(e)
            logger.warning(f"⚠️ Vertex AI TTS error ({error_type}) - falling back to gTTS: {error_str[:200]}")
            return None
    
    def _generate_with_gtts(self, text: str) -> Optional[bytes]:
        """Generate audio using gTTS (fallback)"""
        try:
            from gtts import gTTS
            
            # Clean text
            clean_text = text.strip()
            if not clean_text:
                return None
            
            # Generate audio
            tts = gTTS(text=clean_text, lang='en', tld='com', slow=False)
            
            # Save to bytes buffer
            audio_buffer = io.BytesIO()
            tts.write_to_fp(audio_buffer)
            audio_buffer.seek(0)
            audio_bytes = audio_buffer.read()
            
            logger.info(f"✅ gTTS successful - generated {len(audio_bytes)} bytes")
            return audio_bytes
            
        except ImportError:
            logger.error("❌ gTTS not installed. Install with: pip install gtts")
            return None
        except Exception as e:
            logger.error(f"❌ gTTS error: {type(e).__name__}: {e}")
            return None
    
    def synthesize(self, text: str) -> Optional[bytes]:
        """
        Synthesize text to speech
        Tries Vertex AI TTS first, falls back to gTTS
        """
        if not text or len(text.strip()) == 0:
            logger.warning("⚠️ Empty text provided for TTS")
            return None
        
        # Try Vertex AI TTS first
        audio = self._generate_with_vertex_tts(text)
        if audio:
            return audio
        
        # Fallback to gTTS
        logger.info("🎤 Falling back to gTTS for TTS")
        return self._generate_with_gtts(text)

# Global instance
_tts_service = None

def get_tts_service() -> TTSService:
    """Get or create TTS service instance"""
    global _tts_service
    if _tts_service is None:
        _tts_service = TTSService()
    return _tts_service

