"""
Speech-to-Text Service using Google Cloud Speech-to-Text API with free fallback
"""
import logging
import os
from typing import Optional
from pydub import AudioSegment
import io
import tempfile
from app.config import settings

logger = logging.getLogger(__name__)

class SpeechToTextService:
    """Service for transcribing audio to text using Google Cloud Speech-to-Text"""
    
    def __init__(self):
        self._client = None
        self._client_lock = None
        self._initialize_client()
    
    def _initialize_client(self):
        """Initialize Google Cloud Speech-to-Text client"""
        try:
            import threading
            from google.cloud import speech
            
            self._client_lock = threading.Lock()
            
            # Get credentials path
            credentials_path = settings.GOOGLE_APPLICATION_CREDENTIALS
            if credentials_path and not os.path.isabs(credentials_path):
                # If relative path, make it relative to backend directory
                credentials_path = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                    credentials_path
                )
            
            # Set environment variable for credentials if available
            if credentials_path and os.path.exists(credentials_path):
                os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = credentials_path
            
            # Initialize client
            try:
                self._client = speech.SpeechClient()
                logger.info("✅ Google Cloud Speech-to-Text client initialized")
            except Exception as e:
                logger.warning(f"Failed to initialize Speech-to-Text client: {e}")
                logger.warning("Speech-to-Text will use Gemini Live API as fallback")
                self._client = None
                
        except ImportError:
            logger.warning("google-cloud-speech not installed. Install with: pip install google-cloud-speech")
            logger.warning("Speech-to-Text will use Gemini Live API as fallback")
            self._client = None
        except Exception as e:
            logger.error(f"Error initializing Speech-to-Text service: {e}")
            self._client = None
    
    def _convert_audio_to_linear16(self, audio_bytes: bytes, input_format: str = "webm") -> Optional[bytes]:
        """
        Convert audio to LINEAR16 format (16kHz, mono, 16-bit PCM) required by Google Speech-to-Text
        """
        try:
            # Load audio from bytes
            audio = AudioSegment.from_file(
                io.BytesIO(audio_bytes),
                format=input_format
            )
            
            # Convert to LINEAR16: 16kHz, mono, 16-bit
            audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
            
            # Export as raw PCM (LINEAR16)
            pcm_buffer = io.BytesIO()
            audio.export(pcm_buffer, format="raw", codec=None)
            return pcm_buffer.getvalue()
            
        except Exception as e:
            logger.error(f"Error converting audio to LINEAR16: {e}")
            return None
    
    def transcribe_audio(
        self,
        audio_bytes: bytes,
        language_code: str = "en-US",
        audio_format: Optional[str] = None
    ) -> Optional[str]:
        """
        Transcribe audio bytes to text using Google Cloud Speech-to-Text
        
        Args:
            audio_bytes: Audio data in bytes
            language_code: Language code (default: "en-US")
            audio_format: Audio format hint (webm, wav, mp3, etc.). If None, will try to detect.
        
        Returns:
            Transcribed text or None if transcription fails
        """
        # Try Google Cloud Speech-to-Text first (supports WebM/Opus natively - no conversion!)
        if self._client:
            try:
                return self._transcribe_with_google_speech(audio_bytes, language_code, audio_format)
            except Exception as e:
                logger.warning(f"Google Speech-to-Text failed: {e}, trying Gemini Live API fallback")
        
        # Fallback to Gemini Live API for transcription
        try:
            return self._transcribe_with_gemini_live(audio_bytes, language_code, audio_format)
        except Exception as e:
            logger.warning(f"Gemini Live API transcription failed: {e}, trying free Whisper fallback")
        
        # Final fallback: Free OpenAI Whisper (completely free, no API key needed)
        try:
            return self._transcribe_with_whisper(audio_bytes, language_code, audio_format)
        except Exception as e:
            logger.error(f"All transcription methods failed: {e}")
            return None
    
    def _transcribe_with_google_speech(
        self,
        audio_bytes: bytes,
        language_code: str,
        audio_format: Optional[str]
    ) -> Optional[str]:
        """Transcribe using Google Cloud Speech-to-Text API"""
        try:
            from google.cloud import speech
            
            # Detect audio format if not provided
            if not audio_format:
                # Check for common audio formats
                if audio_bytes[:4] == b'\x1a\x45\xdf\xa3':  # WebM header
                    audio_format = "webm"
                elif audio_bytes[:4] == b'RIFF':  # WAV header
                    audio_format = "wav"
                elif audio_bytes[:3] == b'ID3' or audio_bytes[:2] == b'\xff\xfb':  # MP3
                    audio_format = "mp3"
                else:
                    audio_format = "webm"  # Default to webm
            
            # Use native format support - no conversion needed!
            # Google Cloud Speech-to-Text supports WebM/Opus directly
            if audio_format.lower() == "webm":
                # WebM/Opus - send directly, no conversion!
                encoding = speech.RecognitionConfig.AudioEncoding.WEBM_OPUS
                sample_rate = 48000  # WebM/Opus typically uses 48kHz
                logger.info("✅ Using WebM_OPUS encoding directly (no conversion needed)")
            elif audio_format.lower() == "mp3":
                encoding = speech.RecognitionConfig.AudioEncoding.MP3
                sample_rate = None  # MP3 sample rate is detected automatically
            elif audio_format.lower() in ["ogg", "opus"]:
                encoding = speech.RecognitionConfig.AudioEncoding.OGG_OPUS
                sample_rate = 48000
            elif audio_format.lower() == "wav":
                # Try LINEAR16 for WAV
                linear16_audio = self._convert_audio_to_linear16(audio_bytes, "wav")
                if linear16_audio:
                    audio_bytes = linear16_audio
                    encoding = speech.RecognitionConfig.AudioEncoding.LINEAR16
                    sample_rate = 16000
                else:
                    # Fallback: try FLAC
                    encoding = speech.RecognitionConfig.AudioEncoding.FLAC
                    sample_rate = None
            else:
                # Default: try LINEAR16 with conversion
                linear16_audio = self._convert_audio_to_linear16(audio_bytes, audio_format)
                if linear16_audio:
                    audio_bytes = linear16_audio
                    encoding = speech.RecognitionConfig.AudioEncoding.LINEAR16
                    sample_rate = 16000
                else:
                    # Last resort: try FLAC
                    encoding = speech.RecognitionConfig.AudioEncoding.FLAC
                    sample_rate = None
            
            # Configure recognition
            config_params = {
                "encoding": encoding,
                "language_code": language_code,
                "enable_automatic_punctuation": True,
            }
            # Only set sample_rate if specified (some encodings don't need it)
            if sample_rate:
                config_params["sample_rate_hertz"] = sample_rate
            
            config = speech.RecognitionConfig(**config_params)
            
            audio = speech.RecognitionAudio(content=audio_bytes)
            
            # Perform transcription
            response = self._client.recognize(config=config, audio=audio)
            
            # Extract transcribed text
            if response.results:
                transcribed_text = ""
                for result in response.results:
                    if result.alternatives:
                        transcribed_text += result.alternatives[0].transcript + " "
                return transcribed_text.strip()
            
            return None
            
        except Exception as e:
            logger.error(f"Google Speech-to-Text API error: {e}")
            raise
    
    def _transcribe_with_gemini_live(
        self,
        audio_bytes: bytes,
        language_code: str,
        audio_format: Optional[str]
    ) -> Optional[str]:
        """Transcribe using Gemini Live API as fallback"""
        try:
            from google import genai
            import asyncio
            
            # Get credentials for Vertex AI
            credentials_path = settings.GOOGLE_APPLICATION_CREDENTIALS
            if credentials_path and not os.path.isabs(credentials_path):
                credentials_path = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                    credentials_path
                )
            
            # Initialize client with Vertex AI
            project_id = settings.GEMINI_LIVE_PROJECT_ID or settings.GOOGLE_CLOUD_PROJECT_ID or "voice-v2-team"
            location = settings.GEMINI_LIVE_LOCATION or "us-central1"
            
            if credentials_path and os.path.exists(credentials_path):
                os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = credentials_path
            
            client = genai.Client(vertexai=True, project=project_id, location=location)
            model_name = settings.GEMINI_LIVE_MODEL or "gemini-live-2.5-flash-native-audio"
            
            # Use async function in sync context
            async def transcribe_async():
                async with client.aio.live.connect(
                    model=model_name,
                    config={"response_modalities": ["TEXT"]}  # Only text, no audio output
                ) as session:
                    # Send audio directly - Gemini Live API supports WebM/Opus natively
                    # No conversion needed - avoid ffmpeg entirely
                    if audio_format and audio_format.lower() == "webm":
                        # Send WebM directly - no conversion
                        await session.send_realtime_input(
                            media=genai.types.Blob(
                                data=audio_bytes,
                                mime_type='audio/webm;codecs=opus'  # WebM with Opus codec
                            )
                        )
                    else:
                        # For other formats, try to send as-is or convert only if necessary
                        # Try WebM first (most common from browser)
                        try:
                            await session.send_realtime_input(
                                media=genai.types.Blob(
                                    data=audio_bytes,
                                    mime_type='audio/webm;codecs=opus'
                                )
                            )
                        except:
                            # Fallback: try PCM conversion only if WebM fails
                            pcm_audio = self._convert_audio_to_linear16(audio_bytes, audio_format or "webm")
                            if pcm_audio:
                                await session.send_realtime_input(
                                    media=genai.types.Blob(
                                        data=pcm_audio,
                                        mime_type='audio/pcm;rate=16000'
                                    )
                                )
                            else:
                                raise Exception("Failed to send audio to Gemini Live API")
                    await session.send_realtime_input(audio_stream_end=True)
                    
                    # Collect transcribed text
                    transcribed_text = ""
                    async for message in session.receive():
                        if hasattr(message, 'text') and message.text:
                            transcribed_text += message.text + " "
                        elif hasattr(message, 'server_content') and message.server_content:
                            server_content = message.server_content
                            if hasattr(server_content, 'user_turn') and server_content.user_turn:
                                if hasattr(server_content.user_turn, 'parts'):
                                    for part in server_content.user_turn.parts:
                                        if hasattr(part, 'text') and part.text:
                                            transcribed_text += part.text + " "
                    
                    return transcribed_text.strip()
            
            # Run async function
            try:
                loop = asyncio.get_event_loop()
            except RuntimeError:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
            
            return loop.run_until_complete(transcribe_async())
            
        except Exception as e:
            logger.error(f"Gemini Live API transcription error: {e}")
            raise
    
    def _transcribe_with_whisper(
        self,
        audio_bytes: bytes,
        language_code: str,
        audio_format: Optional[str]
    ) -> Optional[str]:
        """Transcribe using free Whisper (completely free, no API key needed)"""
        try:
            # Try faster-whisper first (much faster)
            try:
                from faster_whisper import WhisperModel
                
                logger.info("🎤 Using free faster-whisper for transcription (no API key needed)")
                
                # Load Whisper model (base model for good balance of speed and accuracy)
                model = WhisperModel("base", device="cpu", compute_type="int8")
                
                # Save audio to temporary file
                file_ext = audio_format or "webm"
                with tempfile.NamedTemporaryFile(delete=False, suffix=f'.{file_ext}') as temp_file:
                    temp_file.write(audio_bytes)
                    temp_path = temp_file.name
                
                try:
                    # Transcribe audio
                    segments, info = model.transcribe(
                        temp_path,
                        language=language_code.split("-")[0] if language_code else "en",
                        task="transcribe"
                    )
                    
                    # Collect all segments
                    transcribed_text = " ".join([segment.text for segment in segments]).strip()
                    
                    if transcribed_text:
                        logger.info(f"✅ Whisper transcription successful: '{transcribed_text[:50]}...'")
                        return transcribed_text
                    else:
                        logger.warning("⚠️ Whisper returned empty transcription")
                        return None
                        
                finally:
                    # Clean up temp file
                    try:
                        os.unlink(temp_path)
                    except Exception:
                        pass
                        
            except ImportError:
                # Fallback to openai-whisper if faster-whisper not available
                import whisper
                
                logger.info("🎤 Using free openai-whisper for transcription (no API key needed)")
                
                # Load Whisper model
                model = whisper.load_model("base")
                
                # Save audio to temporary file
                file_ext = audio_format or "webm"
                with tempfile.NamedTemporaryFile(delete=False, suffix=f'.{file_ext}') as temp_file:
                    temp_file.write(audio_bytes)
                    temp_path = temp_file.name
                
                try:
                    # Transcribe audio
                    result = model.transcribe(
                        temp_path,
                        language=language_code.split("-")[0] if language_code else "en",
                        task="transcribe"
                    )
                    
                    transcribed_text = result.get("text", "").strip()
                    
                    if transcribed_text:
                        logger.info(f"✅ Whisper transcription successful: '{transcribed_text[:50]}...'")
                        return transcribed_text
                    else:
                        logger.warning("⚠️ Whisper returned empty transcription")
                        return None
                        
                finally:
                    # Clean up temp file
                    try:
                        os.unlink(temp_path)
                    except Exception:
                        pass
                    
        except ImportError:
            logger.warning("⚠️ Whisper not installed. Install with: pip install faster-whisper")
            logger.warning("⚠️ Or: pip install openai-whisper (slower but works)")
            raise
        except Exception as e:
            logger.error(f"Whisper transcription error: {e}")
            raise