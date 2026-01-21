"""
Speech-to-Text and Text-to-Speech API Routes
"""
from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel
import logging
import io
from typing import Optional
from app.services.chat_service import ChatService
from app.services.speech_to_text_service import SpeechToTextService
from app.services.tts_service import get_tts_service

logger = logging.getLogger(__name__)
router = APIRouter()

chat_service = ChatService()
stt_service = SpeechToTextService()
tts_service = get_tts_service()  # Use separate TTS service

class TTSRequest(BaseModel):
    """Text-to-speech request model"""
    text: str

class STTResponse(BaseModel):
    """Speech-to-text response model"""
    text: str
    language_code: Optional[str] = None

@router.post("/tts/synthesize")
async def synthesize_speech(request: TTSRequest):
    """
    Synthesize text to speech using Gemini-TTS (with gTTS fallback)
    """
    try:
        if not request.text or len(request.text.strip()) == 0:
            raise HTTPException(status_code=400, detail="Text cannot be empty")
        
        logger.info(f"🎤 TTS request received: text length={len(request.text)}, text preview='{request.text[:50]}...'")
        
        # Use separate TTS service (Vertex AI with gTTS fallback)
        # This doesn't affect speech-to-speech functionality
        audio_bytes = tts_service.synthesize(request.text)
        
        if not audio_bytes:
            error_msg = (
                "Failed to generate audio. Possible causes:\n"
                "1. Vertex AI TTS client not initialized (check GOOGLE_APPLICATION_CREDENTIALS)\n"
                "2. gTTS fallback also failed (check if gtts is installed)\n"
                "3. Text too short (minimum 3 characters required)\n"
                "Check server logs for detailed error messages."
            )
            logger.error(f"❌ TTS synthesis failed: {error_msg}")
            raise HTTPException(status_code=500, detail=error_msg)
        
        logger.info(f"✅ TTS synthesis successful: generated {len(audio_bytes)} bytes")
        
        # Return audio as streaming response
        return StreamingResponse(
            io.BytesIO(audio_bytes),
            media_type="audio/mpeg",
            headers={
                "Content-Disposition": "inline; filename=speech.mp3",
                "Content-Length": str(len(audio_bytes))
            }
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"❌ TTS error: {type(e).__name__}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Speech synthesis error: {str(e)}")

@router.post("/stt/transcribe", response_model=STTResponse)
async def transcribe_audio(
    audio: UploadFile = File(..., description="Audio file to transcribe (WAV, MP3, WebM, etc.)"),
    language_code: Optional[str] = Form("en-US", description="Language code for transcription (default: en-US)")
):
    """
    Transcribe audio to text using Google Cloud Speech-to-Text API (with Gemini Live API fallback)
    
    Supports various audio formats: WAV, MP3, WebM, OGG, etc.
    Audio will be automatically converted to the required format.
    """
    try:
        # Read audio file
        audio_bytes = await audio.read()
        
        if not audio_bytes or len(audio_bytes) == 0:
            raise HTTPException(status_code=400, detail="Empty audio file provided")
        
        # Detect audio format from filename or content type
        audio_format = None
        if audio.filename:
            # Extract format from filename extension
            filename_lower = audio.filename.lower()
            if filename_lower.endswith('.wav'):
                audio_format = "wav"
            elif filename_lower.endswith('.mp3'):
                audio_format = "mp3"
            elif filename_lower.endswith('.webm'):
                audio_format = "webm"
            elif filename_lower.endswith('.ogg') or filename_lower.endswith('.opus'):
                audio_format = "ogg"
            elif filename_lower.endswith('.m4a'):
                audio_format = "m4a"
        
        # Try to detect from content type
        if not audio_format and audio.content_type:
            if "wav" in audio.content_type.lower():
                audio_format = "wav"
            elif "mp3" in audio.content_type.lower() or "mpeg" in audio.content_type.lower():
                audio_format = "mp3"
            elif "webm" in audio.content_type.lower():
                audio_format = "webm"
            elif "ogg" in audio.content_type.lower() or "opus" in audio.content_type.lower():
                audio_format = "ogg"
        
        # Transcribe audio
        transcribed_text = stt_service.transcribe_audio(
            audio_bytes=audio_bytes,
            language_code=language_code,
            audio_format=audio_format
        )
        
        if not transcribed_text:
            raise HTTPException(
                status_code=400,
                detail="Failed to transcribe audio. Please check audio format and ensure it contains speech."
            )
        
        return STTResponse(
            text=transcribed_text,
            language_code=language_code
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"STT error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Speech transcription error: {str(e)}")

@router.post("/stt/transcribe-base64")
async def transcribe_audio_base64(
    audio_base64: str = Form(..., description="Base64-encoded audio data"),
    language_code: Optional[str] = Form("en-US", description="Language code for transcription"),
    audio_format: Optional[str] = Form(None, description="Audio format (wav, mp3, webm, etc.)")
):
    """
    Transcribe base64-encoded audio to text
    
    Useful for client-side audio recording that sends base64-encoded audio data.
    """
    try:
        import base64
        
        # Decode base64 audio
        try:
            audio_bytes = base64.b64decode(audio_base64)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid base64 audio data: {str(e)}")
        
        if not audio_bytes or len(audio_bytes) == 0:
            raise HTTPException(status_code=400, detail="Empty audio data provided")
        
        # Transcribe audio
        transcribed_text = stt_service.transcribe_audio(
            audio_bytes=audio_bytes,
            language_code=language_code,
            audio_format=audio_format
        )
        
        if not transcribed_text:
            raise HTTPException(
                status_code=400,
                detail="Failed to transcribe audio. Please check audio format and ensure it contains speech."
            )
        
        return STTResponse(
            text=transcribed_text,
            language_code=language_code
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"STT base64 error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Speech transcription error: {str(e)}")
