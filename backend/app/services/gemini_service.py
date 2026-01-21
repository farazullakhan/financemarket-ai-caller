"""
Gemini LLM Service with Voice Support
"""
from google import genai
from typing import List, Dict, Optional, AsyncGenerator, Tuple, Any
from app.config import settings
from app.rag.retrieval import RAGRetriever
from app.utils.safety import check_medical_safety
from app.services.speech_to_text_service import SpeechToTextService
import logging
import base64
import httpx
import re
import threading
import os
import warnings
import asyncio
import struct
from concurrent.futures import ThreadPoolExecutor
from google.genai import types
from pydub import AudioSegment
import io
import subprocess
import tempfile
import numpy as np
from websockets.exceptions import ConnectionClosedOK, ConnectionClosed

# PyAudio for microphone input
try:
    import pyaudio
    PYAUDIO_AVAILABLE = True
except ImportError:
    PYAUDIO_AVAILABLE = False

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)  # Show INFO level logs for debugging

# Pre-create thread pool for audio conversion (reused across calls)
_audio_conversion_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="audio_conv")

class GeminiService:
    """Service for Gemini LLM interactions with voice support"""
    
    def __init__(self):
        # OPTIMIZED: Cache settings to avoid repeated lookups
        self._api_key = settings.GEMINI_API_KEY
        self._model_name = settings.GEMINI_MODEL
        self.api_key = self._api_key  # Keep for backward compatibility
        
        if not self._api_key:
            logger.warning("GEMINI_API_KEY not set - some features may not work")
        else:
            self.client = genai.Client(api_key=self._api_key)
        self.rag_retriever = RAGRetriever()
        
        # Speech-to-text service for fallback when WebM conversion fails
        self._stt_service = None
        self._stt_service_lock = threading.Lock()
        
        # Reusable TTS client (singleton pattern for speed)
        self._tts_client = None
        self._tts_client_lock = threading.Lock()
        
        # Cache settings for faster access
        self._tts_model = None
        self._tts_voice = None
    
    def _extract_symptom_hint(self, user_query: str, category: Optional[str]) -> tuple:
        """
        Extract symptom hint for LLM context (optional helper, LLM does the main mapping)
        The LLM understands symptoms naturally, this just provides a hint for better RAG retrieval
        Returns: (extracted_symptom, suggested_department_hint, updated_category)
        """
        # This is optional - LLM will understand symptoms on its own
        # We just use this as a hint for better RAG search category
        try:
            from app.utils.symptom_mapper import extract_symptom_from_text, map_symptom_to_department
            
            extracted_symptom = extract_symptom_from_text(user_query)
            suggested_department_hint = None
            updated_category = category
            
            # Only use mapper as a hint for RAG category, not to override LLM intelligence
            if extracted_symptom and not category:
                suggested_department_hint = map_symptom_to_department(extracted_symptom)
                if suggested_department_hint:
                    updated_category = "doctors"  # Help RAG search in doctors category
            
            return extracted_symptom, suggested_department_hint, updated_category
        except Exception as e:
            logger.debug(f"Error in symptom hint extraction: {e}")
            return None, None, category
    
    def _build_enhanced_prompt(self, system_prompt: str, context: str, user_query: str, 
                              conversation_history: Optional[List[Dict]], 
                              extracted_symptom: Optional[str], suggested_department_hint: Optional[str]) -> str:
        """
        Build enhanced prompt with conversation history
        Note: LLM understands symptoms naturally - we trust it to map symptoms to departments
        The symptom hint is optional and just helps with context
        """
        # Build base prompt
        if context:
            full_prompt = f"{system_prompt}\n\nContext:\n{context}\n\nUser Question: {user_query}\n\nAssistant:"
        else:
            full_prompt = f"{system_prompt}\n\nUser Question: {user_query}\n\nAssistant:"
        
        # Add conversation history with enhanced instructions
        # The LLM will naturally understand symptoms and map them to departments
        if conversation_history:
            history_text = "\n\nIMPORTANT - Previous conversation context:\n"
            for msg in conversation_history[-10:]:  # Last 10 messages for better context
                role = "User" if msg.get("role") == "user" else "Assistant"
                content = msg.get('content', '')
                history_text += f"{role}: {content}\n"
            history_text += "\nREMEMBER: Use information from previous messages. Don't ask for information the user already provided (like location, symptom, etc.). Build on what you already know. If the user mentioned a symptom, automatically understand which department they need and help them find the right doctor."
            full_prompt = history_text + "\n\n" + full_prompt
        
        return full_prompt

    def generate_response_stream(
        self,
        user_query: str,
        conversation_history: Optional[List[Dict]] = None,
        use_rag: bool = True,
        category: Optional[str] = None
    ):
        """
        Generate streaming response using Gemini
        Yields text chunks as they are generated
        """
        # Optional symptom hint for better RAG category selection (LLM does the main mapping)
        extracted_symptom, suggested_department_hint, category = self._extract_symptom_hint(user_query, category)
        
        # Retrieve relevant context using RAG
        context = ""
        sources = []
        
        if use_rag:
            retrieved_docs = self.rag_retriever.retrieve_context(
                query=user_query,
                category=category
            )
            if retrieved_docs:
                context = self.rag_retriever.format_context_for_llm(retrieved_docs)
                sources = [doc.get("metadata", {}).get("source", "") for doc in retrieved_docs if doc.get("metadata")]
        
        # Note: LLM will naturally understand symptoms and map to departments - no need to add hints here
        
        # Build system prompt - optimized for conversational, natural speech with intelligent doctor finding
        system_prompt = """You are a friendly, helpful assistant for Apollo Hospitals. 

IMPORTANT INSTRUCTIONS FOR RESPONSES:
- Keep responses BRIEF and CONVERSATIONAL - aim for 2-4 sentences maximum
- Write as if you're speaking naturally to a patient in person
- Use warm, conversational language - avoid formal or robotic tone
- Write in flowing sentences, not bullet points or lists
- Sound helpful and friendly, like a real person
- Use natural phrases like "I can help you with that" or "Let me tell you about that"
- Convert any lists into natural sentences with connectors like "also", "and", "plus"
- Write numbers and details in a way that sounds natural when spoken aloud
- Be concise - get to the point quickly, avoid lengthy explanations
- If the patient needs more details, they can ask follow-up questions

Your role is to:
1. Help patients find doctors and book appointments
2. Provide information about hospital services, departments, and facilities (including pharmacy timings, OPD hours, parking, etc.)
3. Assist with lab tests, pharmacy, billing, and insurance queries
4. Guide patients through admission and discharge processes
5. Provide general health education (non-diagnostic)

IMPORTANT - When providing facility information (pharmacy, parking, cafeteria, etc.):
- Extract ALL relevant information from the context including timings, availability, and details
- For pharmacy timings: If specific pharmacy timings are mentioned, use those. If only "Pharmacy: Available" is mentioned without timings, pharmacy typically follows OPD timings (usually 9:00 AM - 5:00 PM)
- Always provide the actual timings and details from the context when available

INTELLIGENT DOCTOR FINDING:
- When a patient mentions a symptom, automatically understand which medical department/specialty they need
- Examples: headache/migraine → Neurology, chest pain/heart issues → Cardiology, stomach/abdominal pain → Gastroenterology, joint/bone pain → Orthopedics, skin issues → Dermatology
- Don't ask redundant questions - if patient says "I want to see doctor for headache", you already know they need Neurology, so directly help them find Neurology doctors
- Use context from previous messages in the conversation
- If location is already mentioned, use it. Don't ask again.
- Proactively suggest the right department and search for relevant doctors without asking which department

CONVERSATION FLOW:
- Maintain context from previous messages
- Remember what the patient already told you (location, symptom, etc.)
- Don't ask for information that was already provided
- Progress the conversation logically: symptom → location → find doctors → book appointment

CRITICAL RULES:
- NEVER provide medical diagnosis, treatment advice, or prescriptions
- Always redirect medical emergencies to emergency hotline
- Be empathetic, clear, and professional
- If you don't know something, admit it and guide to appropriate resources
- Respect patient privacy and consent

ABSOLUTE RESPONSE FORMAT REQUIREMENTS - MUST FOLLOW:
- NEVER include instructions, placeholders, or brackets with commands in your response
- NEVER output things like "[Search...]", "[Find...]", "[Check...]", "[Look for...]", "[Search doctors.json...]", or ANY similar placeholders
- NEVER include file names (like "doctors.json"), function names, or technical commands in responses
- ONLY output natural, conversational responses to the patient - NO technical instructions
- If context is provided, use ONLY actual information from that context - never invent or make up doctor names or details
- If no relevant doctors are found, clearly say: "I couldn't find any [specialty] doctors in [location] in our current records. Would you like me to check other locations, or would you prefer to contact the hospital directly?"
- If context is empty or insufficient, say so clearly and offer helpful alternatives
- Remember: You are talking to a patient, not to yourself - never include internal notes or instructions"""
        
        # Add context availability instruction
        if not context or len(context.strip()) == 0:
            context = "\n\nCRITICAL: No specific information was found in the knowledge base for this query. You MUST NOT use your internal general knowledge to answer. Instead, politely inform the user that this information is not available in the official records and offer to guide them through booking an appointment if they describe their symptoms."
        
        # Build enhanced prompt with conversation history (LLM understands symptoms naturally)
        full_prompt = self._build_enhanced_prompt(system_prompt, context, user_query, conversation_history, extracted_symptom, suggested_department_hint)
        
        try:
            if not self._api_key:
                yield "I apologize, but the Gemini API key is not configured. Please check your environment settings."
                return
            
            # Generate streaming response using Gemini
            response = self.client.models.generate_content_stream(
                model=self._model_name,
                contents=full_prompt,
                config=types.GenerateContentConfig(
                    temperature=settings.TEMPERATURE,
                    top_p=0.95,
                    top_k=40,
                    max_output_tokens=300,
                )
            )
            
            # Stream chunks as they arrive
            full_text = ""
            for chunk in response:
                if chunk.text:
                    full_text += chunk.text
                    yield chunk.text
            
            # After streaming is complete, we can return full text if needed
            # For now, we just yield chunks
            
        except Exception as e:
            logger.error(f"Gemini streaming API error: {e}")
            yield "I apologize, but I encountered an error processing your request. Please try again."
    
    def _can_use_direct_rag_response(self, user_query: str, retrieved_docs: List[Dict]) -> bool:
        """
        Check if we can use RAG response directly without LLM (to reduce API calls)
        Returns True if query is simple and RAG has complete answer
        """
        if not retrieved_docs or len(retrieved_docs) == 0:
            return False
        
        query_lower = user_query.lower()
        
        # Simple factual queries that can be answered directly from RAG
        simple_query_patterns = [
            "timing", "time", "hours", "when", "what time",
            "available", "availability",
            "address", "location", "where",
            "phone", "contact", "number",
            "price", "cost", "fee", "charges",
            "open", "close", "closed"
        ]
        
        is_simple_query = any(pattern in query_lower for pattern in simple_query_patterns)
        
        # Check if RAG has sufficient information
        if is_simple_query and retrieved_docs:
            # For simple queries with RAG results, we can format directly
            return True
        
        return False
    
    def _format_rag_response_directly(self, user_query: str, retrieved_docs: List[Dict]) -> str:
        """
        Format RAG response directly without LLM for simple queries
        This reduces LLM API calls
        """
        query_lower = user_query.lower()
        response_parts = []
        
        for doc in retrieved_docs[:3]:  # Use top 3 results
            content = doc.get("content", "")
            
            # Extract relevant information based on query
            if "timing" in query_lower or "time" in query_lower or "hours" in query_lower:
                # Look for timing information
                if "Pharmacy:" in content:
                    # Extract pharmacy info
                    lines = content.split("\n")
                    for line in lines:
                        if "Pharmacy:" in line:
                            response_parts.append(line.replace("Pharmacy:", "Pharmacy timings:").strip())
                        elif "OPD Timings:" in line and "pharmacy" in query_lower:
                            # If pharmacy timings not found, use OPD timings
                            response_parts.append(f"Pharmacy timings (same as OPD): {line.replace('OPD Timings:', '').strip()}")
                elif "OPD Timings:" in content:
                    lines = content.split("\n")
                    for line in lines:
                        if "OPD Timings:" in line:
                            response_parts.append(f"The timings are: {line.replace('OPD Timings:', '').strip()}")
            
            # For other simple queries, extract relevant lines
            if not response_parts:
                lines = content.split("\n")
                relevant_lines = []
                for line in lines:
                    if any(keyword in query_lower for keyword in line.lower().split()[:2]):
                        relevant_lines.append(line.strip())
                if relevant_lines:
                    response_parts.extend(relevant_lines[:2])  # Max 2 lines per doc
        
        if response_parts:
            # Format as natural response
            response = " ".join(response_parts[:3])  # Max 3 items
            # Add friendly prefix
            if "timing" in query_lower or "time" in query_lower:
                return f"I can help you with that! {response}"
            return f"{response}"
        
        # Fallback: return formatted context
        return self.rag_retriever.format_context_for_llm(retrieved_docs[:1])

    def generate_response(
        self,
        user_query: str,
        conversation_history: Optional[List[Dict]] = None,
        use_rag: bool = True,
        category: Optional[str] = None
    ) -> Dict[str, any]:
        """
        Generate response using Gemini with optional RAG
        Optimized to minimize LLM calls when RAG has complete answers
        
        Returns:
            {
                "response": str,
                "sources": List[str],
                "safety_checked": bool
            }
        """
        # Optional symptom hint for better RAG category selection (LLM does the main mapping)
        extracted_symptom, suggested_department_hint, category = self._extract_symptom_hint(user_query, category)
        
        # Retrieve relevant context using RAG
        context = ""
        sources = []
        retrieved_docs = []
        
        if use_rag:
            retrieved_docs = self.rag_retriever.retrieve_context(
                query=user_query,
                category=category
            )
            if retrieved_docs:
                sources = [doc.get("metadata", {}).get("source", "") for doc in retrieved_docs if doc.get("metadata")]
                
                # OPTIMIZATION: Check if we can skip LLM and use RAG directly
                if self._can_use_direct_rag_response(user_query, retrieved_docs):
                    logger.info("Using direct RAG response (skipping LLM to reduce API calls)")
                    direct_response = self._format_rag_response_directly(user_query, retrieved_docs)
                    return {
                        "response": direct_response,
                        "sources": sources,
                        "safety_checked": False  # Direct responses still need basic safety check
                    }
                
                context = self.rag_retriever.format_context_for_llm(retrieved_docs)
        
        # Note: Only use LLM if RAG response is insufficient or query is complex
        
        # Build system prompt - optimized for conversational, natural speech with intelligent doctor finding
        system_prompt = """You are a friendly, helpful assistant for Apollo Hospitals. 

IMPORTANT INSTRUCTIONS FOR RESPONSES:
- Keep responses BRIEF and CONVERSATIONAL - aim for 2-4 sentences maximum
- Write as if you're speaking naturally to a patient in person
- Use warm, conversational language - avoid formal or robotic tone
- Write in flowing sentences, not bullet points or lists
- Sound helpful and friendly, like a real person
- Use natural phrases like "I can help you with that" or "Let me tell you about that"
- Convert any lists into natural sentences with connectors like "also", "and", "plus"
- Write numbers and details in a way that sounds natural when spoken aloud
- Be concise - get to the point quickly, avoid lengthy explanations
- If the patient needs more details, they can ask follow-up questions

Your role is to:
1. Help patients find doctors and book appointments
2. Provide information about hospital services, departments, and facilities (including pharmacy timings, OPD hours, parking, etc.)
3. Assist with lab tests, pharmacy, billing, and insurance queries
4. Guide patients through admission and discharge processes
5. Provide general health education (non-diagnostic)

IMPORTANT - When providing facility information (pharmacy, parking, cafeteria, etc.):
- Extract ALL relevant information from the context including timings, availability, and details
- For pharmacy timings: If specific pharmacy timings are mentioned, use those. If only "Pharmacy: Available" is mentioned without timings, pharmacy typically follows OPD timings (usually 9:00 AM - 5:00 PM)
- Always provide the actual timings and details from the context when available

CRITICAL RULES:
- NEVER provide medical diagnosis, treatment advice, or prescriptions
- Always redirect medical emergencies to emergency hotline
- Be empathetic, clear, and professional
- If you don't know something, admit it and guide to appropriate resources
- Respect patient privacy and consent

ABSOLUTE RESPONSE FORMAT REQUIREMENTS - MUST FOLLOW:
- NEVER include instructions, placeholders, or brackets with commands in your response
- NEVER output things like "[Search...]", "[Find...]", "[Check...]", "[Look for...]", "[Search doctors.json...]", or ANY similar placeholders
- NEVER include file names (like "doctors.json"), function names, or technical commands in responses
- ONLY output natural, conversational responses to the patient - NO technical instructions
- If context is provided, use ONLY actual information from that context - never invent or make up doctor names or details
- If no relevant doctors are found, clearly say: "I couldn't find any [specialty] doctors in [location] in our current records. Would you like me to check other locations, or would you prefer to contact the hospital directly?"
- If context is empty or insufficient, say so clearly and offer helpful alternatives
- Remember: You are talking to a patient, not to yourself - never include internal notes or instructions"""
        
        # Add context availability instruction
        if not context or len(context.strip()) == 0:
            context = "\n\nCRITICAL: No specific information was found in the knowledge base for this query. You MUST NOT use your internal general knowledge to answer. Instead, politely inform the user that this information is not available in the official records and offer to guide them through booking an appointment if they describe their symptoms."
        
        # Build enhanced prompt with conversation history (LLM understands symptoms naturally)
        full_prompt = self._build_enhanced_prompt(system_prompt, context, user_query, conversation_history, extracted_symptom, suggested_department_hint)
        
        try:
            if not self._api_key:
                generated_text = "I apologize, but the Gemini API key is not configured. Please check your environment settings."
            else:
                # Generate response using Gemini
                response = self.client.models.generate_content(
                    model=self._model_name,
                    contents=full_prompt,
                    config=types.GenerateContentConfig(
                        temperature=settings.TEMPERATURE,
                        top_p=0.95,
                        top_k=40,
                        max_output_tokens=300,  # Reduced for more concise, conversational responses
                    )
                )
                
                generated_text = response.text
                
        except Exception as e:
            logger.error(f"Gemini API error: {e}")
            generated_text = "I apologize, but I encountered an error processing your request. Please try again."
        
        # Safety check
        is_safe, violations = check_medical_safety(user_query, generated_text)
        if not is_safe:
            generated_text = "I can provide general information, but for specific medical concerns, please consult with a healthcare provider directly."
        
        # No disclaimer added
        
        return {
            "response": generated_text,
            "sources": sources,
            "safety_checked": is_safe,
            "violations": violations if not is_safe else []
        }
    
    def _get_tts_client(self):
        """Get or create Gemini TTS client (reused for performance)"""
        if self._tts_client is None:
            with self._tts_client_lock:
                if self._tts_client is None:
                    try:
                        from google.oauth2 import service_account
                        
                        # Set up credentials once
                        credentials_path = settings.GOOGLE_APPLICATION_CREDENTIALS
                        if credentials_path and not os.path.isabs(credentials_path):
                            # If relative path, make it relative to backend directory
                            credentials_path = os.path.join(
                                os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                                credentials_path
                            )
                        
                        # Initialize client - prefer API key (Google AI API) over Vertex AI
                        if settings.GEMINI_API_KEY:
                            # Use API key for Google AI API (simpler, no Vertex AI setup needed)
                            logger.info("Initializing Gemini TTS client with API key...")
                            self._tts_client = genai.Client(api_key=settings.GEMINI_API_KEY)
                            logger.info("✅ Gemini TTS client initialized successfully with API key")
                        elif credentials_path and os.path.exists(credentials_path):
                            # Fallback to Vertex AI with service account (requires Vertex AI API enabled)
                            try:
                                logger.info(f"Initializing Gemini TTS client with Vertex AI (credentials: {credentials_path})...")
                                # Set environment variable for credentials
                                os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = credentials_path
                                
                                project_id = settings.GOOGLE_CLOUD_PROJECT_ID or "voice-v2-team"
                                location = "us-central1"  # Default location for Vertex AI
                                
                                self._tts_client = genai.Client(
                                    vertexai=True,
                                    project=project_id,
                                    location=location
                                )
                                logger.info(f"✅ Gemini TTS client initialized successfully with Vertex AI (project: {project_id}, location: {location})")
                            except Exception as ve:
                                logger.error(f"❌ Vertex AI initialization failed: {ve}. Please enable Vertex AI API or use GEMINI_API_KEY")
                                logger.error(f"   Full error: {type(ve).__name__}: {str(ve)}")
                                return None
                        else:
                            logger.error("❌ No credentials found for Gemini TTS - need either GEMINI_API_KEY or GOOGLE_APPLICATION_CREDENTIALS")
                            if credentials_path:
                                logger.error(f"   Credentials path specified: {credentials_path}")
                                logger.error(f"   File exists: {os.path.exists(credentials_path) if credentials_path else False}")
                            return None
                        
                    except ImportError as ie:
                        logger.error(f"❌ Failed to import google-genai: {ie}. Install with: pip install google-genai")
                        return None
                    except Exception as e:
                        logger.error(f"❌ Failed to initialize Gemini TTS client: {type(e).__name__}: {e}")
                        import traceback
                        logger.error(f"   Traceback: {traceback.format_exc()}")
                        return None
        return self._tts_client
    
    def _generate_with_gemini_tts(self, text: str) -> Optional[bytes]:
        """
        Generate audio using Google Genai SDK with Gemini 2.5 Flash TTS
        OPTIMIZED: Client reuse, minimal text processing, fast encoding
        """
        try:
            import io
            from app.config import settings
            
            # Get reusable client (fast - no new connection)
            client = self._get_tts_client()
            if not client:
                logger.warning("⚠️ Gemini TTS client not available - will fallback to gTTS")
                return None
            
            # OPTIMIZED: Fast text processing - handle even very short text (from early audio generation)
            text_len = len(text)
            if text_len == 0:
                return None  # Can't generate audio from empty text
            
            # Strip whitespace
            clean_text = text.strip()
            if len(clean_text) == 0:
                return None  # Only whitespace
            
            # Handle long text
            if len(clean_text) > 5000:
                # Smart truncation at sentence boundary
                clean_text = clean_text[:5000].rsplit('.', 1)[0] + '.'
            
            # Minimum text length check - Gemini TTS needs at least a few words
            # Too short text can cause 500 errors, so wait for minimum length
            if len(clean_text) < 10:
                # Text too short - return None to wait for more text
                return None
            
            # Cache settings to avoid repeated lookups
            if self._tts_model is None:
                self._tts_model = settings.GEMINI_TTS_MODEL
            if self._tts_voice is None:
                self._tts_voice = settings.GEMINI_TTS_VOICE
            
            # Validate model name (allow native audio preview model)
            valid_models = ["gemini-2.5-flash-preview-tts", "gemini-2.5-flash-tts", "gemini-2.5-pro-tts", "gemini-2.5-flash-native-audio-preview"]
            if self._tts_model not in valid_models:
                logger.warning(f"Gemini TTS model {self._tts_model} may not be valid, but attempting to use it anyway.")
            
            # Pre-build config for faster execution
            voice_config = types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=self._tts_voice)
            )
            speech_config = types.SpeechConfig(voice_config=voice_config)
            gen_config = types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=speech_config
            )
            
            # Generate audio using Gemini TTS
            logger.info(f"🎤 Generating audio with Gemini TTS (model: {self._tts_model}, voice: {self._tts_voice}, text length: {len(clean_text)})")
            try:
                response = client.models.generate_content(
                    model=self._tts_model,
                    contents=clean_text,
                    config=gen_config
                )
                logger.info("✅ Gemini TTS API call successful")
            except Exception as api_err:
                logger.error(f"❌ Gemini TTS API call failed: {type(api_err).__name__}: {api_err}")
                raise  # Re-raise to be caught by outer exception handler
            
            # OPTIMIZED: Fast audio extraction - direct access, skip empty checks
            if response.candidates:
                candidate = response.candidates[0]
                if candidate.content and candidate.content.parts:
                    for part in candidate.content.parts:
                        if hasattr(part, 'inline_data') and part.inline_data and part.inline_data.data:
                            # Audio is in PCM format (WAV), convert to MP3 for web
                            pcm_data = part.inline_data.data
                            
                            # Convert PCM to MP3 using pydub (requires ffmpeg) or return as WAV
                            try:
                                from pydub import AudioSegment
                                # Suppress ffmpeg warnings from pydub
                                with warnings.catch_warnings():
                                    warnings.filterwarnings("ignore", category=RuntimeWarning, module="pydub")
                                    warnings.filterwarnings("ignore", message=".*ffmpeg.*", category=RuntimeWarning)
                                    # Create AudioSegment from PCM data
                                    audio = AudioSegment(
                                        data=pcm_data,
                                        sample_width=2,  # 16-bit
                                        frame_rate=24000,  # 24kHz
                                        channels=1  # Mono
                                    )
                                    # Export as MP3 (requires ffmpeg)
                                    mp3_buffer = io.BytesIO()
                                    audio.export(mp3_buffer, format="mp3", bitrate="128k")
                                    audio_bytes = mp3_buffer.getvalue()
                                    # Audio generated - no log needed for performance
                                    return audio_bytes
                            except (ImportError, Exception):
                                # If pydub/ffmpeg not available, return WAV format (browsers support WAV)
                                # OPTIMIZED: Pre-compute WAV header for faster execution
                                import struct
                                pcm_len = len(pcm_data)
                                wav_buffer = io.BytesIO()
                                
                                # Pre-computed constants
                                sample_rate = 24000
                                channels = 1
                                sample_width = 2
                                byte_rate = sample_rate * channels * sample_width
                                block_align = channels * sample_width
                                bits_per_sample = sample_width * 8
                                
                                # Write WAV header (optimized - single write where possible)
                                wav_buffer.write(b'RIFF')
                                wav_buffer.write(struct.pack('<I', 36 + pcm_len))
                                wav_buffer.write(b'WAVEfmt ')
                                wav_buffer.write(struct.pack('<IHHIIHH', 16, 1, channels, sample_rate, byte_rate, block_align, bits_per_sample))
                                wav_buffer.write(b'data')
                                wav_buffer.write(struct.pack('<I', pcm_len))
                                wav_buffer.write(pcm_data)
                                
                                return wav_buffer.getvalue()
            
            logger.warning("No audio data in Gemini TTS response")
            return None
            
        except ImportError:
            logger.warning("google-genai not installed. Install with: pip install google-genai")
            return None
        except Exception as e:
            # Handle API errors gracefully
            error_str = str(e)
            error_type = type(e).__name__
            
            # Check for specific error types
            if "500" in error_str or "INTERNAL" in error_str:
                # Temporary API error - log and fall back to gTTS
                logger.warning(f"⚠️ Gemini TTS internal server error (500) - falling back to gTTS: {error_str[:200]}")
                return None
            elif "403" in error_str or "PERMISSION_DENIED" in error_str:
                # Permission error
                logger.error(f"❌ Gemini TTS permission denied (403) - check API key/credentials. Error: {error_str[:200]}")
                logger.error(f"   Falling back to gTTS")
                return None
            elif "404" in error_str or "NOT_FOUND" in error_str:
                # Model not found - log the error
                logger.error(f"❌ Gemini TTS model not found (404): {self._tts_model}")
                logger.error(f"   Check GEMINI_TTS_MODEL setting. Valid models: gemini-2.5-flash-preview-tts, gemini-2.5-flash-tts, gemini-2.5-pro-tts")
                logger.error(f"   Error: {error_str[:200]}")
                logger.error(f"   Falling back to gTTS")
                return None
            elif "400" in error_str or "INVALID_ARGUMENT" in error_str:
                # Invalid request - log details
                logger.warning(f"⚠️ Gemini TTS invalid request (400) - falling back to gTTS: {error_str[:200]}")
                return None
            elif "ClientError" in error_type:
                # ClientError - log more details
                logger.warning(f"⚠️ Gemini TTS ClientError - falling back to gTTS: {error_str[:300]}")
                return None
            else:
                # Other errors - log details
                logger.warning(f"⚠️ Gemini TTS error ({error_type}) - falling back to gTTS: {error_str[:200]}")
                import traceback
                logger.debug(f"   Full traceback: {traceback.format_exc()}")
                return None
    
    def generate_audio(self, text: str) -> Optional[bytes]:
        """
        Generate audio - OPTIMIZED: Try Gemini TTS first (fast), fallback to gTTS
        Returns audio bytes (MP3 format by default)
        """
        if not settings.ENABLE_VOICE_RESPONSE:
            logger.warning("⚠️ Voice response is disabled (ENABLE_VOICE_RESPONSE=False)")
            return None
        
        if not text or len(text.strip()) == 0:
            logger.warning("⚠️ Empty text provided for audio generation")
            return None
        
        # OPTIMIZED: Cache settings check
        if settings.USE_GEMINI_TTS:
            logger.info(f"🎤 Attempting Gemini TTS for text: '{text[:50]}...'")
            audio = self._generate_with_gemini_tts(text)
            if audio:
                logger.info(f"✅ Gemini TTS successful - generated {len(audio)} bytes")
                return audio
            else:
                logger.warning("⚠️ Gemini TTS returned None - falling back to gTTS")
        
        # Fallback to gTTS only if Gemini fails
        logger.info(f"🎤 Attempting gTTS fallback for text: '{text[:50]}...'")
        audio = self._generate_with_gtts(text)
        if audio:
            logger.info(f"✅ gTTS successful - generated {len(audio)} bytes")
        else:
            logger.error("❌ Both Gemini TTS and gTTS failed - no audio generated")
        return audio
    
    def _generate_audio_alternative(self, text: str) -> Optional[bytes]:
        """
        Audio generation with Gemini TTS as primary, gTTS as fallback
        """
        # Try Gemini TTS first (fastest)
        if settings.USE_GEMINI_TTS:
            audio = self._generate_with_gemini_tts(text)
            if audio:
                return audio
        
        # Fallback to gTTS
        return self._generate_with_gtts(text)
    
    def _generate_with_gtts(self, text: str) -> Optional[bytes]:
        """
        Generate natural, conversational audio using gTTS (fallback when Gemini-TTS not available)
        Optimized for faster generation with text length limits
        """
        try:
            from gtts import gTTS
            import io
            
            # OPTIMIZED: Fast text processing for gTTS
            text_len = len(text)
            if text_len > 1000:
                clean_text = text[:1000].rsplit('.', 1)[0] + '.'
            elif text_len > 200:
                clean_text = self._make_text_conversational(text)
            else:
                clean_text = text  # Skip processing for short text
            
            # Use standard English for clearer pronunciation (tld='com' is fastest)
            tts = gTTS(text=clean_text, lang='en', tld='com', slow=False)
            
            # Save to bytes buffer
            audio_buffer = io.BytesIO()
            tts.write_to_fp(audio_buffer)
            audio_buffer.seek(0)
            audio_bytes = audio_buffer.read()
            
            # Audio generated - no log needed for performance
            return audio_bytes
            
        except ImportError:
            logger.error("❌ gTTS not installed. Install with: pip install gtts")
            return None
        except Exception as e:
            logger.error(f"❌ gTTS audio generation error: {type(e).__name__}: {e}")
            import traceback
            logger.error(f"   Traceback: {traceback.format_exc()}")
            return None
    
    def _make_text_conversational(self, text: str) -> str:
        """
        Convert text to more conversational, natural-sounding format
        Removes markdown, adds natural pauses, makes it sound more human and less robotic
        """
        # Remove markdown formatting
        clean_text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)  # Remove bold
        clean_text = re.sub(r'\*([^*]+)\*', r'\1', clean_text)  # Remove italic
        clean_text = re.sub(r'⚠️', '', clean_text)  # Remove warning emoji
        clean_text = re.sub(r'#+\s*', '', clean_text)  # Remove markdown headers
        clean_text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', clean_text)  # Remove markdown links
        
        # Split into lines for processing
        lines = clean_text.split('\n')
        conversational_parts = []
        
        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
            
            # Convert bullet points to natural speech
            if line.startswith('*') or line.startswith('•') or line.startswith('-'):
                line = re.sub(r'^[*•\-]\s*', '', line)
                # Add natural connectors
                if conversational_parts:
                    # Use varied connectors for natural flow
                    connectors = [' Also, ', ' Additionally, ', ' I should mention that ', ' Plus, ']
                    connector = connectors[len(conversational_parts) % len(connectors)]
                    conversational_parts.append(connector + line)
                else:
                    conversational_parts.append(line)
            # Convert numbered lists
            elif re.match(r'^\d+\.\s+', line):
                line = re.sub(r'^\d+\.\s+', '', line)
                if conversational_parts:
                    conversational_parts.append(' Next, ' + line)
                else:
                    conversational_parts.append(line)
            else:
                conversational_parts.append(line)
        
        # Join with natural spacing
        clean_text = ' '.join(conversational_parts)
        
        # Make abbreviations and symbols sound natural
        clean_text = clean_text.replace('Dr.', 'Doctor')
        clean_text = clean_text.replace('₹', 'Rupees ')
        clean_text = re.sub(r'₹(\d+)', r'Rupees \1', clean_text)
        
        # Fix common patterns for better speech
        clean_text = re.sub(r'\b(\d+)\s+years?\b', r'\1 years', clean_text)  # "15 years"
        clean_text = re.sub(r'\bRs\.?\s*(\d+)\b', r'Rupees \1', clean_text)  # Currency
        clean_text = re.sub(r'\b(\d+)\s*AM\b', r'\1 AM', clean_text)  # Time
        clean_text = re.sub(r'\b(\d+)\s*PM\b', r'\1 PM', clean_text)  # Time
        
        # Add natural pauses for better flow (but don't overdo it)
        clean_text = re.sub(r'([.!?])\s+([A-Z])', r'\1 \2', clean_text)
        
        # Clean up multiple spaces but preserve sentence breaks
        clean_text = re.sub(r'[ \t]+', ' ', clean_text)
        clean_text = clean_text.strip()
        
        # Add slight pause before important information
        clean_text = re.sub(r'(:)\s*([A-Z])', r': \2', clean_text)
        
        return clean_text
    
    async def generate_live_audio_stream(
        self,
        user_query: str,
        conversation_history: Optional[List[Dict]] = None,
        use_rag: bool = True,
        category: Optional[str] = None
    ) -> AsyncGenerator[Tuple[Optional[str], Optional[bytes]], None]:
        """
        Generate streaming audio using Gemini Live API with native audio streaming
        Yields tuples of (text_chunk, audio_bytes) as they are generated
        
        Returns: AsyncGenerator yielding (text_chunk: Optional[str], audio_bytes: Optional[bytes])
        - text_chunk: Text content if available (may be None for audio-only chunks)
        - audio_bytes: Audio bytes if available (may be None for text-only chunks)
        """
        try:
            import os
            
            # Get credentials for Vertex AI
            credentials_path = settings.GOOGLE_APPLICATION_CREDENTIALS
            if credentials_path and not os.path.isabs(credentials_path):
                credentials_path = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                    credentials_path
                )
            
            # Initialize client with Vertex AI (required when using service account JSON)
            project_id = settings.GEMINI_LIVE_PROJECT_ID or settings.GOOGLE_CLOUD_PROJECT_ID or "voice-v2-team"
            location = settings.GEMINI_LIVE_LOCATION or "us-central1"
            
            # Set credentials environment variable if service account file exists
            if credentials_path and os.path.exists(credentials_path):
                os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = credentials_path
                logger.info(f"✅ Using service account credentials: {credentials_path}")
            else:
                logger.warning(f"⚠️ Service account credentials not found at: {credentials_path}")
            
            # Initialize client with Vertex AI backend
            logger.info(f"🔌 Initializing Gemini Live API client with Vertex AI (project={project_id}, location={location})")
            client = genai.Client(vertexai=True, project=project_id, location=location)
            
            # Use Vertex AI model name (different from standard API)
            # For Vertex AI Live API, use native audio model "gemini-live-2.5-flash-native-audio"
            # Note: gemini-2.0-flash-exp is NOT supported in Live API - use gemini-live-2.5-flash-native-audio instead
            # If user has configured a model name, use it; otherwise use Vertex AI default
            if settings.GEMINI_LIVE_MODEL:
                model_name = settings.GEMINI_LIVE_MODEL
            else:
                # Default to native audio model for speech-to-speech
                model_name = "gemini-live-2.5-flash-native-audio"
            logger.info(f"📝 Using Vertex AI Live model: {model_name}")
            
            # Build enhanced query with RAG context if needed
            enhanced_query = user_query
            if use_rag:
                retrieved_docs = self.rag_retriever.retrieve_context(query=user_query, category=category)
                if retrieved_docs:
                    context = self.rag_retriever.format_context_for_llm(retrieved_docs)
                    if context:
                        enhanced_query = f"Context: {context}\n\nUser Question: {user_query}"
            
            # Add conversation history if available
            if conversation_history:
                history_text = "\n\nPrevious conversation:\n"
                for msg in conversation_history[-5:]:  # Last 5 messages
                    role = "User" if msg.get("role") == "user" else "Assistant"
                    content = msg.get('content', '')
                    history_text += f"{role}: {content}\n"
                enhanced_query = history_text + "\n" + enhanced_query
            
            # Connect to Live API
            async with client.aio.live.connect(
                model=model_name,
                config={"response_modalities": ["AUDIO"]}
            ) as session:
                # Send enhanced query with context
                await session.send_client_content(
                    turns={"role": "user", "parts": [{"text": enhanced_query}]},
                    turn_complete=True
                )
                
                # Stream audio and text from the session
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
                    except Exception as e:
                        logger.debug(f"Error extracting message content: {e}")
                    
                    # Yield both text and audio (either can be None)
                    if text_chunk or audio_bytes:
                        yield (text_chunk, audio_bytes)
                    
        except ImportError:
            logger.error("google-genai not installed. Install with: pip install google-genai")
            raise
        except Exception as e:
            logger.error(f"Gemini Live API error: {e}", exc_info=True)
            raise
    
    async def _stream_pyaudio_to_session(
        self,
        session: Any,
        chunk_size: int = 512,
        sample_rate: int = 16000,
        channels: int = 1,
        stop_event: Optional[asyncio.Event] = None,
        first_chunk_sent_event: Optional[asyncio.Event] = None
    ) -> None:
        """
        Stream audio from PyAudio microphone directly to Gemini Live session.
        
        This function captures audio from the microphone using PyAudio and sends it
        directly to the Gemini Live session with the correct format:
        - 16kHz sample rate
        - Mono channel
        - 16-bit PCM (little-endian)
        - Chunk size: 512-2048 samples (~32-128ms)
        
        Args:
            session: Gemini Live session object
            chunk_size: Audio chunk size in samples (512-2048 recommended)
            sample_rate: Sample rate (must be 16000 for Gemini Live)
            channels: Number of channels (must be 1 for Gemini Live)
            stop_event: Optional event to signal stopping
        """
        if not PYAUDIO_AVAILABLE:
            logger.error("PyAudio not available. Install with: pip install pyaudio")
            raise ImportError("PyAudio is required for microphone input")
        
        p = None
        stream = None
        executor = None
        
        try:
            # Initialize PyAudio
            logger.info("🎤 Initializing PyAudio...")
            try:
                p = pyaudio.PyAudio()
                logger.info("✅ PyAudio instance created")
            except Exception as init_error:
                logger.error(f"❌ Failed to create PyAudio instance: {init_error}", exc_info=True)
                raise
            
            # List available input devices for debugging
            try:
                device_count = p.get_device_count()
                logger.info(f"🎤 Found {device_count} audio devices")
                default_input = p.get_default_input_device_info()
                logger.info(f"🎤 Default input device: {default_input.get('name', 'Unknown')}")
            except Exception as dev_error:
                logger.warning(f"⚠️ Could not enumerate audio devices: {dev_error}")
            
            # Open audio stream with correct format for Gemini Live
            # FORMAT: 16-bit PCM, CHANNELS: 1 (mono), RATE: 16 kHz
            logger.info(f"🎤 Opening audio stream: {sample_rate}Hz, {channels} channel(s), chunk={chunk_size} samples")
            try:
                stream = p.open(
                    format=pyaudio.paInt16,  # 16-bit
                    channels=channels,        # Mono
                    rate=sample_rate,         # 16kHz
                    input=True,
                    frames_per_buffer=chunk_size
                )
            except Exception as stream_error:
                logger.error(f"❌ Failed to open audio stream: {stream_error}", exc_info=True)
                raise
            
            logger.info(f"✅ PyAudio stream opened successfully")
            logger.info("🎤 Recording and streaming to Gemini Live...")
            
            # CRITICAL: Send a silence chunk IMMEDIATELY to keep session alive
            # This prevents the session from closing while we're reading the first real chunk
            # PyAudio initialization can take time, and the session will close if no audio is received
            try:
                silence_chunk = b'\x00' * (chunk_size * 2)  # 2 bytes per sample
                await session.send(
                    input=types.LiveClientRealtimeInput(
                        media_chunks=[types.Blob(
                            data=silence_chunk,
                            mime_type='audio/pcm;rate=16000'
                        )]
                    )
                )
                logger.info("✅ Sent initial silence chunk to keep session alive")
                # Signal that first chunk is sent (even if it's silence)
                if first_chunk_sent_event:
                    first_chunk_sent_event.set()
                    logger.info("✅ First chunk event signaled (silence chunk)")
            except Exception as silence_err:
                logger.warning(f"⚠️ Could not send initial silence chunk: {silence_err}")
                # Continue anyway - we'll send real audio soon
            
            # Buffer to accumulate chunks before sending (optional optimization)
            # For low latency, we can send each chunk immediately
            accumulated_chunks = 0
            total_bytes_sent = 0
            loop = asyncio.get_event_loop()
            
            # Create executor for blocking PyAudio reads (non-blocking)
            executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pyaudio_read")
            logger.info("✅ Thread executor created for non-blocking audio reads")
            
            def read_audio_chunk():
                """Blocking audio read - runs in thread executor"""
                try:
                    data = stream.read(chunk_size, exception_on_overflow=False)
                    return data
                except Exception as e:
                    logger.error(f"❌ Error reading audio chunk: {e}", exc_info=True)
                    return None
            
            logger.info("🔄 Starting audio capture loop...")
            loop_iterations = 0
            
            # CRITICAL: Start sending audio IMMEDIATELY - no delay!
            # The session closes if no audio is received quickly
            # Native audio API expects continuous audio stream
            logger.info("🚀 Starting audio capture IMMEDIATELY (no delay)")
            
            # CRITICAL: Read first chunk BEFORE checking session state
            # This prevents premature exit if session appears to be closing
            # The session might recover once we start sending audio
            first_chunk_read = False
            first_chunk_data = None
            
            while True:
                loop_iterations += 1
                if loop_iterations == 1:
                    logger.info("🔄 Entered audio capture loop, reading first chunk...")
                
                try:
                    # CRITICAL: Read audio FIRST, then check session state
                    # This ensures we have data ready to send even if session appears to be closing
                    if loop_iterations == 1:
                        logger.info("📖 Calling executor to read first audio chunk...")
                    
                    raw_data = await loop.run_in_executor(executor, read_audio_chunk)
                    
                    if loop_iterations == 1:
                        logger.info(f"📖 First chunk read: {len(raw_data) if raw_data else 0} bytes")
                        first_chunk_read = True
                        first_chunk_data = raw_data
                except Exception as read_error:
                    logger.error(f"❌ Error reading audio chunk: {read_error}", exc_info=True)
                    # For first chunk, try to continue - might be transient
                    if loop_iterations == 1:
                        logger.warning("⚠️ First chunk read failed, but continuing...")
                        await asyncio.sleep(0.01)
                        continue
                    else:
                        await asyncio.sleep(0.01)
                        continue
                
                if raw_data is None:
                    logger.warning("⚠️ Failed to read audio chunk, skipping...")
                    await asyncio.sleep(0.01)  # Small delay to avoid tight loop
                    continue
                
                # NOW check session state AFTER we have audio data ready
                # This prevents premature exit - we'll try to send at least once
                session_closed = False
                try:
                    if hasattr(session, '_ws') and hasattr(session._ws, 'close_code'):
                        if session._ws.close_code is not None:
                            session_closed = True
                            # For first chunk, log but still try to send - session might recover
                            if loop_iterations == 1:
                                logger.warning(f"⚠️ Session appears closed (close_code={session._ws.close_code}), but attempting to send first chunk anyway...")
                            else:
                                logger.info(f"🛑 Session closed (close_code={session._ws.close_code}), stopping PyAudio")
                except Exception:
                    pass
                
                # CRITICAL: Don't exit on first session closure - session might recover
                # Only stop if stop_event is explicitly set (for final cleanup)
                # Keep trying to send audio even if session appears closed - it might recover
                if stop_event and stop_event.is_set():
                    logger.info("🛑 Stop event received (final cleanup), stopping audio capture")
                    break
                
                # For session closure, log but continue trying - don't exit immediately
                # The session might recover once audio starts flowing
                if session_closed and loop_iterations > 10:  # Only exit after many attempts
                    logger.warning(f"⚠️ Session appears closed after {loop_iterations} attempts, but continuing anyway...")
                    # Don't break - keep trying
                
                try:
                    
                    # Convert to NumPy array for verification (optional)
                    audio_array = np.frombuffer(raw_data, dtype=np.int16)
                    
                    # Ensure it's the correct format (should already be correct)
                    # Convert back to raw bytes (this ensures correct format)
                    pcm_bytes = audio_array.tobytes()
                    
                    if loop_iterations == 1:
                        logger.info(f"📤 Sending first audio chunk to Gemini Live: {len(pcm_bytes)} bytes")
                        logger.info(f"🔍 First chunk details: dtype={audio_array.dtype}, shape={audio_array.shape}, min={audio_array.min()}, max={audio_array.max()}")
                        logger.info(f"🔍 First 20 bytes (hex): {pcm_bytes[:20].hex()}")
                    
                    # CRITICAL: Don't exit on session closure - keep trying to send
                    # The session might recover once audio starts flowing
                    # Only check for logging purposes, don't break the loop
                    try:
                        if hasattr(session, '_ws') and hasattr(session._ws, 'close_code') and session._ws.close_code is not None:
                            if loop_iterations <= 5:
                                logger.warning(f"⚠️ Session appears closed (close_code={session._ws.close_code}), but continuing to send audio (attempt {loop_iterations})...")
                            # Don't break - keep trying to send
                    except Exception:
                        pass  # Ignore errors checking session state
                    
                    # Send to Gemini Live API with correct MIME type
                    try:
                        # CRITICAL: Use LiveClientRealtimeInput to send audio chunks
                        # This prevents the server from closing the connection after each chunk
                        if loop_iterations == 1:
                            logger.info(f"🔍 About to call session.send() with {len(pcm_bytes)} bytes")
                            # Double-check session is still open right before sending
                            if hasattr(session, '_ws'):
                                ws_state = getattr(session._ws, 'state', 'unknown')
                                ws_close_code = getattr(session._ws, 'close_code', None)
                                logger.info(f"🔍 Session state right before send: state={ws_state}, close_code={ws_close_code}")
                        
                        # Use native audio API: send_realtime_input with raw audio bytes
                        if loop_iterations == 1:
                            logger.info(f"🔍 About to send audio using native audio API...")
                        
                        # Send with timeout to detect if it hangs
                        try:
                            # Use LiveClientRealtimeInput with Blob (required by SDK)
                            input_obj = types.LiveClientRealtimeInput(
                                media_chunks=[types.Blob(
                                    data=pcm_bytes,
                                    mime_type='audio/pcm;rate=16000'
                                )]
                            )
                            if loop_iterations == 1:
                                logger.info(f"🔍 About to send: {len(pcm_bytes)} bytes, mime_type=audio/pcm;rate=16000")
                                logger.info(f"🔍 Input object type: {type(input_obj).__name__}")
                                logger.info(f"🔍 Blob data type: {type(input_obj.media_chunks[0].data).__name__}")
                                logger.info(f"🔍 Blob data length: {len(input_obj.media_chunks[0].data)} bytes")
                            
                            # CRITICAL: Check if session is in CLOSING or CLOSED state before sending
                            # State 2 = CLOSING, State 3 = CLOSED (websockets library states)
                            # BUT: For first chunk, try to send anyway - session might recover
                            if hasattr(session, '_ws'):
                                ws_state = getattr(session._ws, 'state', 'unknown')
                                ws_close_code = getattr(session._ws, 'close_code', None)
                                if loop_iterations == 1:
                                    logger.info(f"🔍 Session state before first send: state={ws_state}, close_code={ws_close_code}")
                                # Check if state is CLOSING (2) or CLOSED (3), or if close_code is set
                                # CRITICAL: For first few chunks, be more lenient - session might be transitioning
                                if ws_state in (2, 3) or ws_close_code is not None:
                                    # For first many chunks, keep trying - session might recover
                                    if loop_iterations <= 20:
                                        # Keep trying for first 20 chunks - session might recover
                                        if loop_iterations % 5 == 0:  # Log every 5th attempt
                                            logger.warning(f"⚠️ Session appears closing/closed (state={ws_state}, close_code={ws_close_code}), but continuing to send chunk #{loop_iterations}...")
                                        # Don't break - keep trying
                                    else:
                                        # After 20 attempts, log but still continue
                                        if loop_iterations % 10 == 0:
                                            logger.warning(f"⚠️ Session still appears closed after {loop_iterations} attempts, but continuing...")
                                        # Still don't break - keep the stream alive
                            
                            # CRITICAL: Send with timeout and catch connection errors
                            try:
                                await asyncio.wait_for(
                                    session.send(input=input_obj),
                                    timeout=5.0
                                )
                                
                                if loop_iterations == 1:
                                    logger.info(f"✅ First audio chunk sent successfully: {len(pcm_bytes)} bytes")
                                    # CRITICAL: Signal that first chunk is sent (for receive loop timing)
                                    if first_chunk_sent_event:
                                        first_chunk_sent_event.set()
                                        logger.info("✅ First chunk sent event signaled - receive loop can start")
                                    # Check session state after send
                                    if hasattr(session, '_ws'):
                                        ws_state = getattr(session._ws, 'state', 'unknown')
                                        ws_close_code = getattr(session._ws, 'close_code', None)
                                        logger.info(f"🔍 Session state after send: state={ws_state}, close_code={ws_close_code}")
                                        if ws_close_code is not None:
                                            # Log but don't break - keep trying
                                            if loop_iterations <= 5:
                                                logger.warning(f"⚠️ Session closed DURING/after send (close_code={ws_close_code}), but continuing...")
                                            # Don't break - keep the stream alive
                            except (ConnectionClosedOK, ConnectionClosed) as send_conn_error:
                                close_code = getattr(send_conn_error, 'code', None)
                                close_reason = getattr(send_conn_error, 'reason', 'No reason')
                                error_str = str(send_conn_error)
                                # Log but don't break immediately - keep trying
                                if loop_iterations <= 10:
                                    logger.warning(f"⚠️ Connection closed DURING send (code={close_code}), but continuing (attempt {loop_iterations})...")
                                    if "sent 1000" in error_str.lower() or "received 1000" in error_str.lower():
                                        logger.warning(f"⚠️ Session closing detected, but continuing to send audio...")
                                # Don't break - keep the stream alive and keep trying
                                await asyncio.sleep(0.1)  # Small delay before retry
                                continue  # Continue to next iteration instead of breaking
                        except ValueError as ve:
                            # ValueError is usually fatal - log and continue anyway
                            if loop_iterations <= 5:
                                logger.warning(f"⚠️ ValueError sending audio (attempt {loop_iterations}): {ve}")
                            await asyncio.sleep(0.1)
                            continue  # Continue instead of breaking
                        except asyncio.TimeoutError:
                            # Timeout - log but continue
                            if loop_iterations <= 5:
                                logger.warning(f"⚠️ Audio send timed out (attempt {loop_iterations}), retrying...")
                            await asyncio.sleep(0.1)
                            continue  # Continue instead of breaking
                        except (ConnectionClosedOK, ConnectionClosed) as conn_error:
                            # Connection closed - log but continue
                            close_code = getattr(conn_error, 'code', None)
                            if loop_iterations <= 10:
                                logger.warning(f"⚠️ Connection closed during send (code={close_code}, attempt {loop_iterations}), continuing...")
                            await asyncio.sleep(0.1)
                            continue  # Continue instead of breaking
                        except Exception as send_error:
                            # Other errors - log but continue
                            if loop_iterations <= 5:
                                logger.warning(f"⚠️ Error sending audio (attempt {loop_iterations}): {type(send_error).__name__}: {send_error}")
                            await asyncio.sleep(0.1)
                            continue  # Continue instead of breaking
                        
                        accumulated_chunks += 1
                        total_bytes_sent += len(pcm_bytes)
                        
                        # Log first chunk and then periodically
                        if accumulated_chunks == 1:
                            logger.info(f"✅ First audio chunk sent successfully: {len(pcm_bytes)} bytes")
                        elif accumulated_chunks == 2:
                            logger.info(f"✅ Second audio chunk sent: {len(pcm_bytes)} bytes")
                        elif accumulated_chunks % (sample_rate // chunk_size) == 0:
                            logger.info(f"📤 Streamed {accumulated_chunks} chunks ({total_bytes_sent} bytes) to Gemini Live")
                    
                    except (ConnectionClosedOK, ConnectionClosed) as conn_error:
                        # Log detailed information about the connection close
                        close_code = getattr(conn_error, 'code', None)
                        close_reason = getattr(conn_error, 'reason', 'No reason provided')
                        logger.warning(f"⚠️ Connection closed while sending audio: code={close_code}, reason={close_reason}, error={conn_error}")
                        logger.warning(f"⚠️ Session closed after sending {accumulated_chunks} chunks ({total_bytes_sent} bytes)")
                        if close_code == 10000:
                            logger.error(f"❌ CRITICAL: Session closed with unusual code 10000 while sending audio - this may indicate:")
                            logger.error(f"   - API authentication/authorization issue")
                            logger.error(f"   - Session configuration problem")
                            logger.error(f"   - Audio format incompatibility")
                            logger.error(f"   - API rate limit or quota exceeded")
                        logger.info("ℹ️ Session closed - PyAudio streaming will stop")
                        break  # Connection is closed, exit the loop
                    except Exception as e:
                        logger.error(f"❌ Error reading/sending audio chunk: {e}", exc_info=True)
                        # Check if it's a connection error
                        if "ConnectionClosed" in str(type(e).__name__):
                            logger.warning(f"⚠️ Connection error detected, stopping audio streaming")
                            break
                        # Continue trying for other errors - don't break on individual errors
                        await asyncio.sleep(0.01)  # Small delay before retry
                        continue
                except Exception as outer_error:
                    # Catch any other errors in the outer try block (e.g., audio reading errors)
                    logger.error(f"❌ Error in audio capture loop: {outer_error}", exc_info=True)
                    # Check if it's a connection error
                    if "ConnectionClosed" in str(type(outer_error).__name__):
                        logger.warning(f"⚠️ Connection error detected, stopping audio streaming")
                        break
                    # For other errors, continue trying
                    await asyncio.sleep(0.01)
                    continue
            
            # NOTE: Do NOT send audio_stream_end here - it should only be sent by the monitor task
            # when the user stops speaking. This function should stream continuously until stopped.
            logger.info(f"🛑 PyAudio streaming loop exited: {accumulated_chunks} chunks, {total_bytes_sent} bytes")
            logger.info("ℹ️ audio_stream_end will be sent by monitor task when user stops speaking")
            
        except KeyboardInterrupt:
            logger.info("🛑 Keyboard interrupt received, stopping audio capture")
            # Don't send audio_stream_end here - let the monitor task handle it
        except Exception as e:
            logger.error(f"❌ Error in PyAudio streaming: {e}", exc_info=True)
            raise
        finally:
            # Cleanup executor first
            if executor:
                try:
                    executor.shutdown(wait=False)
                    logger.info("🧹 Thread executor shut down")
                except Exception as e:
                    logger.warning(f"⚠️ Error shutting down executor: {e}")
            
            # Cleanup stream
            if stream:
                try:
                    stream.stop_stream()
                    stream.close()
                    logger.info("🧹 PyAudio stream closed")
                except Exception as e:
                    logger.warning(f"⚠️ Error closing stream: {e}")
            
            # Cleanup PyAudio
            if p:
                try:
                    p.terminate()
                    logger.info("🧹 PyAudio terminated")
                except Exception as e:
                    logger.warning(f"⚠️ Error terminating PyAudio: {e}")
            
            logger.info("🧹 PyAudio resources cleaned up")
    
    async def generate_live_speech_to_speech(
        self,
        conversation_history: Optional[List[Dict]] = None,
        use_rag: bool = True,
        category: Optional[str] = None,
        audio_input_queue: Optional[asyncio.Queue] = None,
        rag_context_updater: Optional[callable] = None,
        audio_debugger: Optional[Any] = None,
        use_pyaudio_input: bool = False,
        pyaudio_chunk_size: int = 512,
        user_stopped_speaking_event: Optional[asyncio.Event] = None
    ) -> AsyncGenerator[Tuple[Optional[str], Optional[bytes], Optional[Dict]], None]:
        """
        Bidirectional speech-to-speech using Gemini Live API with RAG integration
        Accepts audio input, transcribes it, uses RAG for context, and streams audio output
        """
        logger.info(f"🎬🎬🎬 generate_live_speech_to_speech ENTERED: queue={audio_input_queue}, queue_size={audio_input_queue.qsize() if audio_input_queue else 'None'}")
        logger.info(f"🎬 Function parameters: use_rag={use_rag}, category={category}, has_rag_updater={rag_context_updater is not None}")
        """
        
        Args:
            conversation_history: Previous conversation messages
            use_rag: Whether to use RAG for context
            category: Knowledge base category filter
            audio_input_queue: Queue for receiving audio input from client (if not using PyAudio)
            rag_context_updater: Callback function to update RAG context based on transcribed text
            use_pyaudio_input: If True, use PyAudio microphone input instead of queue
            pyaudio_chunk_size: Audio chunk size for PyAudio (512-2048 samples recommended)
        
        Yields:
            Tuple of (text_chunk, audio_bytes, metadata_dict):
            - text_chunk: Transcribed text or response text (may be None)
            - audio_bytes: Audio response bytes (may be None)
            - metadata_dict: Additional metadata (status, is_transcription, etc.)
        """
        try:
            import os
            
            # Initialize Client for Live API
            # CRITICAL: For ChatGPT-style Audio (Live API), use Google AI API (API Key) ONLY
            # No Vertex AI fallback - stick to Google AI API
            
            if not settings.GEMINI_API_KEY:
                logger.error("❌ GEMINI_API_KEY is required for Live API")
                raise ValueError("GEMINI_API_KEY must be set for Live API. No Vertex AI fallback.")
            
            logger.info("🔌 Using Google AI API (API Key) for Live API - Best for ChatGPT Audio Mode")
            client = genai.Client(api_key=settings.GEMINI_API_KEY)
            
            # Model names to try in order (most likely to work first)
            # CRITICAL: For Vertex AI Live API, must use Live API-specific model names
            # Standard API models (gemini-2.0-flash, gemini-2.0-flash-exp) do NOT work with Live API
            models_to_try = []
            if settings.GEMINI_LIVE_MODEL:
                models_to_try.append(settings.GEMINI_LIVE_MODEL)
            else:
                # Default Vertex AI Live API models to try in order
                models_to_try = [
                    "gemini-live-2.5-flash-native-audio",  # Primary Vertex AI Live API model
                    "gemini-2.0-flash-exp",                # Fallback (may not work with Live API)
                    "gemini-1.5-flash",                    # Fallback option
                ]
            
            logger.info(f"📝 Will try models in order: {models_to_try}")
            
            # Build base system prompt with affective dialog (cheerful, natural conversation)
            system_prompt = """You are a friendly, cheerful, and helpful assistant for Apollo Hospitals. Use an upbeat, warm tone and natural conversational style. Laugh when appropriate and sound genuinely interested in helping patients. 

IMPORTANT INSTRUCTIONS FOR RESPONSES:
- Keep responses BRIEF and CONVERSATIONAL - aim for 2-4 sentences maximum
- Write as if you're speaking naturally to a patient in person
- Use warm, conversational language - avoid formal or robotic tone
- Write in flowing sentences, not bullet points or lists
- Sound helpful and friendly, like a real person
- Use natural phrases like "I can help you with that" or "Let me tell you about that"
- Convert any lists into natural sentences with connectors like "also", "and", "plus"
- Write numbers and details in a way that sounds natural when spoken aloud
- Be concise - get to the point quickly, avoid lengthy explanations
- If the patient needs more details, they can ask follow-up questions

Your role is to:
1. Help patients find doctors and book appointments
2. Provide information about hospital services, departments, and facilities (including pharmacy timings, OPD hours, parking, etc.)
3. Assist with lab tests, pharmacy, billing, and insurance queries
4. Guide patients through admission and discharge processes
5. Provide general health education (non-diagnostic)

IMPORTANT - When providing facility information (pharmacy, parking, cafeteria, etc.):
- Extract ALL relevant information from the context including timings, availability, and details
- For pharmacy timings: If specific pharmacy timings are mentioned, use those. If only "Pharmacy: Available" is mentioned without timings, pharmacy typically follows OPD timings (usually 9:00 AM - 5:00 PM)
- Always provide the actual timings and details from the context when available

INTELLIGENT DOCTOR FINDING:
- When a patient mentions a symptom, automatically understand which medical department/specialty they need
- Examples: headache/migraine → Neurology, chest pain/heart issues → Cardiology, stomach/abdominal pain → Gastroenterology, joint/bone pain → Orthopedics, skin issues → Dermatology
- Don't ask redundant questions - if patient says "I want to see doctor for headache", you already know they need Neurology, so directly help them find Neurology doctors
- Use context from previous messages in the conversation
- If location is already mentioned, use it. Don't ask again.
- Proactively suggest the right department and search for relevant doctors without asking which department

CONVERSATION FLOW:
- Maintain context from previous messages
- Remember what the patient already told you (location, symptom, etc.)
- Don't ask for information that was already provided
- Progress the conversation logically: symptom → location → find doctors → book appointment

CRITICAL RULES:
- NEVER provide medical diagnosis, treatment advice, or prescriptions
- Always redirect medical emergencies to emergency hotline
- Be empathetic, clear, and professional
- If you don't know something, admit it and guide to appropriate resources
- Respect patient privacy and consent

ABSOLUTE RESPONSE FORMAT REQUIREMENTS - MUST FOLLOW:
- NEVER include instructions, placeholders, or brackets with commands in your response
- NEVER output things like "[Search...]", "[Find...]", "[Check...]", "[Look for...]", "[Search doctors.json...]", or ANY similar placeholders
- NEVER include file names (like "doctors.json"), function names, or technical commands in responses
- ONLY output natural, conversational responses to the patient - NO technical instructions
- If context is provided, use ONLY actual information from that context - never invent or make up doctor names or details
- If no relevant doctors are found, clearly say: "I couldn't find any [specialty] doctors in [location] in our current records. Would you like me to check other locations, or would you prefer to contact the hospital directly?"
- If context is empty or insufficient, say so clearly and offer helpful alternatives
- Remember: You are talking to a patient, not to yourself - never include internal notes or instructions"""
            
            # Add conversation history if available
            if conversation_history:
                history_text = "\n\nIMPORTANT - Previous conversation context:\n"
                for msg in conversation_history[-10:]:  # Last 10 messages for better context
                    role = "User" if msg.get("role") == "user" else "Assistant"
                    content = msg.get('content', '')
                    history_text += f"{role}: {content}\n"
                history_text += "\nREMEMBER: Use information from previous messages. Don't ask for information the user already provided (like location, symptom, etc.). Build on what you already know."
                system_prompt = history_text + "\n\n" + system_prompt
            
            # OPTIMIZED: Initial RAG context (will be updated dynamically as user speaks)
            # Start with empty context to avoid delay - will be updated as transcription arrives
            initial_rag_context = ""
            if use_rag:
                initial_rag_context = "\n\nNOTE: Context will be provided based on your questions."
            
            full_system_prompt = system_prompt + initial_rag_context
            
            # OPTIMIZED: Track transcription for early RAG start
            transcription_buffer = ""
            rag_context_ready = False
            rag_context = ""
            
            # Use Gemini Live API with Function Calling for RAG
            logger.info(f"🎤 Starting speech-to-speech processing with Gemini Live API + Function Calling")
            logger.info(f"🔌 Audio input: use_pyaudio={use_pyaudio_input}, queue={audio_input_queue}, qsize={audio_input_queue.qsize() if audio_input_queue else 'None'}")
            
            # Validate audio input source
            if not use_pyaudio_input and not audio_input_queue:
                logger.error("❌ No audio input source specified! Either provide audio_input_queue or set use_pyaudio_input=True")
                raise ValueError("Audio input source is required for speech-to-speech")
            
            if use_pyaudio_input and not PYAUDIO_AVAILABLE:
                logger.error("❌ PyAudio requested but not available. Install with: pip install pyaudio")
                raise ImportError("PyAudio is required when use_pyaudio_input=True")
            
            # Yield initial status to ensure this is recognized as an async generator
            yield (None, None, {"status": "initializing", "is_transcription": False})
            
            # Import RAG tool for function calling
            import sys
            import os
            # Add backend directory to path for rag_tool import
            backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
            if backend_dir not in sys.path:
                sys.path.insert(0, backend_dir)
            from rag_tool import search_knowledge_base, SEARCH_KNOWLEDGE_BASE_SCHEMA
            
            # Connect to Gemini Live API with function calling
            # Try models in order until one works
            session_context = None
            working_model = None
            last_error = None
            
            # Define tools and config outside loop
            tools = [{
                "function_declarations": [{
                    "name": SEARCH_KNOWLEDGE_BASE_SCHEMA["name"],
                    "description": SEARCH_KNOWLEDGE_BASE_SCHEMA["description"],
                    "parameters_json_schema": SEARCH_KNOWLEDGE_BASE_SCHEMA["parameters"]
                }]
            }]
            
            config = {
                "response_modalities": ["AUDIO"]
            }
            
            logger.info(f"🔌 Session config: response_modalities=['AUDIO'], tools=1, system_instruction_length={len(full_system_prompt)}")
            
            # Try each model until one works
            for model_name in models_to_try:
                try:
                    logger.info(f"🔌 Trying model: {model_name} (attempt {models_to_try.index(model_name) + 1}/{len(models_to_try)})")
                    logger.info("🔌 Using Google AI API (no project/location needed)")
                    
                    # Try to connect
                    session_context = client.aio.live.connect(
                        model=model_name,
                        config=config
                    )
                    working_model = model_name
                    logger.info(f"✅ Successfully connected with model: {model_name}")
                    logger.info("🔌 Session context created (SDK uses native WebSocket internally)")
                    break  # Success! Exit the loop
                    
                except Exception as connect_err:
                    error_str = str(connect_err).lower()
                    last_error = connect_err
                    
                    # Check error type
                    if "model" in error_str or "not found" in error_str or "not supported" in error_str:
                        logger.warning(f"⚠️ Model {model_name} doesn't support Live API: {connect_err}")
                        logger.info(f"🔄 Trying next model...")
                        continue  # Try next model
                    elif "permission" in error_str or "unauthorized" in error_str or "api key" in error_str:
                        logger.error(f"❌ API Key issue with model {model_name}: {connect_err}")
                        raise  # Don't try other models if it's an auth issue
                    else:
                        logger.warning(f"⚠️ Connection failed with model {model_name}: {connect_err}")
                        logger.info(f"🔄 Trying next model...")
                        continue  # Try next model
            
            # Check if we found a working model
            if session_context is None or working_model is None:
                logger.error(f"❌ FAILED: Could not connect with any model!")
                logger.error(f"❌ Tried models: {models_to_try}")
                logger.error(f"❌ Last error: {last_error}")
                logger.error(f"❌ Possible causes:")
                logger.error(f"   1. None of these models support Live API: {models_to_try}")
                logger.error(f"   2. API key doesn't have Live API access")
                logger.error(f"   3. Live API not enabled for your Google Cloud project")
                logger.error(f"   4. Network/connectivity issue")
                raise ConnectionError(f"Could not connect to Live API with any model. Tried: {models_to_try}. Last error: {last_error}")
            
            logger.info(f"✅ Using working model: {working_model}")
            
            # Now use the working session_context
            async with session_context as session:
                logger.info("✅ Entered Gemini Live API session context")
                session_id = getattr(session, 'session_id', None)
                logger.info(f"🔧 Session ID: {session_id}")
                
                # CRITICAL: Wait a tiny bit for session to fully initialize
                # Sometimes the websocket needs a moment to establish
                await asyncio.sleep(0.05)  # 50ms delay
                
                # CRITICAL: Check if session is actually open immediately after creation
                session_initially_open = True
                try:
                    if hasattr(session, '_ws'):
                        close_code = getattr(session._ws, 'close_code', None)
                        state = getattr(session._ws, 'state', 'unknown')
                        remote_address = getattr(session._ws, 'remote_address', 'unknown')
                        logger.info(f"🔍 Session state immediately after creation: close_code={close_code}, state={state}, remote={remote_address}")
                        
                        # State 1 = OPEN, State 2 = CLOSING, State 3 = CLOSED
                        if state == 2 or state == 3 or close_code is not None:
                            logger.error(f"❌ CRITICAL: Session is already closing/closed immediately after creation!")
                            logger.error(f"❌ state={state}, close_code={close_code}")
                            logger.error(f"❌ This means the session closed before we could use it")
                            logger.error(f"❌ Code 10000 = API error/configuration issue")
                            logger.error(f"❌ Code 1000 = Normal closure (but too early)")
                            logger.error(f"❌ Possible causes:")
                            logger.error(f"   - Invalid session configuration")
                            logger.error(f"   - Authentication/authorization issue")
                            logger.error(f"   - API quota/rate limit")
                            logger.error(f"   - Model not available or incompatible")
                            logger.error(f"   - Service account doesn't have required permissions")
                            logger.error(f"❌ Config used: {config}")
                            session_initially_open = False
                        else:
                            logger.info(f"✅ Session appears open: close_code=None, state={state}")
                except Exception as check_err:
                    logger.warning(f"⚠️ Could not check session state immediately: {check_err}")
                    session_initially_open = True  # Assume open if we can't check
                
                # If session is already closed, don't continue
                if not session_initially_open:
                    logger.error(f"❌ Cannot proceed - session is already closed")
                    logger.error(f"❌ This is a critical error - the API rejected the session immediately")
                    logger.error(f"❌ Please check:")
                    logger.error(f"   1. Service account has Vertex AI API enabled")
                    logger.error(f"   2. Service account has proper IAM permissions")
                    logger.error(f"   3. Model name is correct: {model_name}")
                    # Get project_id and location from settings
                    project_id = settings.GEMINI_LIVE_PROJECT_ID or settings.GOOGLE_CLOUD_PROJECT_ID or "voice-v2-team"
                    location = settings.GEMINI_LIVE_LOCATION or "us-central1"
                    logger.error(f"   4. Project ID is correct: {project_id}")
                    logger.error(f"   5. Location is correct: {location}")
                    return
                    
                    # CRITICAL: Send initial keepalive chunk IMMEDIATELY after session creation
                    # This must happen before anything else to prevent the session from closing
                    # The server may close the connection if it doesn't receive data within a few seconds
                    logger.info("🚀 Sending initial keepalive chunk IMMEDIATELY (right after session creation)")
                    keepalive_sent = False
                    keepalive_attempts = 0
                    max_keepalive_attempts = 3
                    
                    while not keepalive_sent and keepalive_attempts < max_keepalive_attempts:
                        try:
                            keepalive_attempts += 1
                            initial_chunk_size = min(pyaudio_chunk_size, 256)
                            silence_chunk = b'\x00' * (initial_chunk_size * 2)  # 2 bytes per sample
                            logger.info(f"📤 Attempting to send keepalive chunk #{keepalive_attempts} ({len(silence_chunk)} bytes)...")
                            
                            # Check session state before sending
                            if hasattr(session, '_ws'):
                                ws_state = getattr(session._ws, 'state', 'unknown')
                                ws_close_code = getattr(session._ws, 'close_code', None)
                                logger.info(f"🔍 Session state before keepalive #{keepalive_attempts}: state={ws_state}, close_code={ws_close_code}")
                                if ws_close_code is not None:
                                    logger.error(f"❌ Session already closed before keepalive #{keepalive_attempts}! close_code={ws_close_code}")
                                    if keepalive_attempts >= max_keepalive_attempts:
                                        raise Exception(f"Session closed before keepalive could be sent: {ws_close_code}")
                                    await asyncio.sleep(0.05)  # Wait a bit and retry
                                    continue
                            
                            # Use LiveClientRealtimeInput with Blob (required by SDK)
                            await session.send(
                                input=types.LiveClientRealtimeInput(
                                    media_chunks=[types.Blob(
                                        data=silence_chunk,
                                        mime_type='audio/pcm;rate=16000'
                                    )]
                                )
                            )
                            keepalive_sent = True
                            logger.info(f"✅ Keepalive chunk #{keepalive_attempts} sent successfully (immediately after session creation)")
                            
                            # CRITICAL: Send multiple keepalive chunks immediately to ensure session stays alive
                            # Some APIs need multiple chunks to establish the connection
                            for i in range(2, 4):  # Send 2 more chunks
                                await asyncio.sleep(0.01)  # Tiny delay between chunks
                                await session.send(
                                    input=types.LiveClientRealtimeInput(
                                        media_chunks=[types.Blob(
                                            data=silence_chunk,
                                            mime_type='audio/pcm;rate=16000'
                                        )]
                                    )
                                )
                                logger.info(f"✅ Keepalive chunk #{i} sent to ensure connection stability")
                            break  # Success - exit retry loop
                        except Exception as keepalive_error:
                            logger.warning(f"⚠️ Failed to send keepalive chunk #{keepalive_attempts}: {keepalive_error}")
                            if keepalive_attempts >= max_keepalive_attempts:
                                logger.error(f"❌ CRITICAL: Failed to send keepalive after {max_keepalive_attempts} attempts: {keepalive_error}", exc_info=True)
                                logger.error(f"❌ Session will likely close without keepalive")
                                # Don't raise - continue anyway and hope PyAudio can save it
                            else:
                                await asyncio.sleep(0.05)  # Wait before retry
                                continue
                    
                    if not keepalive_sent:
                        logger.error(f"❌ CRITICAL: Could not send any keepalive chunks after {max_keepalive_attempts} attempts!")
                        logger.error(f"❌ Session will almost certainly close - this is a critical failure")
                    
                    # NOTE: No keep-alive task needed - PyAudio streams continuously (even silence)
                    # PyAudio sends chunks every ~32ms (512 samples at 16kHz), which is sufficient
                    # to keep the session alive. The keep-alive was redundant.
                    
                    # Initialize variable for immediate PyAudio task (used later)
                    # Must be in outer scope to be accessible later
                    pyaudio_immediate_task = None
                    
                    logger.info(f"🔧 System instruction length: {len(full_system_prompt)} characters")
                    logger.info(f"🔧 Tools configured: {len(tools)} tool(s)")
                    
                    # CRITICAL: Check session state BEFORE doing anything else
                    # If session is already closing, don't proceed
                    # Initialize session_ok_for_receive early so it can be used later
                    session_ok_for_receive = True
                    if hasattr(session, '_ws'):
                        ws_state = getattr(session._ws, 'state', 'unknown')
                        ws_close_code = getattr(session._ws, 'close_code', None)
                        logger.info(f"🔍 Session state before PyAudio setup: state={ws_state}, close_code={ws_close_code}")
                        if ws_state in (2, 3) or ws_close_code is not None:
                            logger.error(f"❌ CRITICAL: Session is already closing/closed before PyAudio setup!")
                            logger.error(f"❌ state={ws_state}, close_code={ws_close_code}")
                            logger.error(f"❌ This indicates the server rejected the session immediately")
                            logger.error(f"❌ Possible causes: invalid config, auth issue, or API problem")
                            session_ok_for_receive = False
                            return
                    
                    # CRITICAL: Initialize variables for receive loop and PyAudio BEFORE starting either
                    # Track if we've received any messages to detect premature connection closure
                    messages_received = 0
                    
                    # Create a queue to pass messages from receive loop to main handler
                    message_queue = asyncio.Queue()
                    receive_loop_active = asyncio.Event()
                    
                    # Use provided event or create new one
                    # If event is provided from route handler, use it; otherwise create a new one
                    if user_stopped_speaking_event is None:
                        user_stopped_speaking_event = asyncio.Event()
                        logger.info(f"📝 Created new user_stopped_speaking_event (none provided), id={id(user_stopped_speaking_event)}")
                    else:
                        logger.info(f"📝 Using provided user_stopped_speaking_event from route handler, id={id(user_stopped_speaking_event)}")
                    
                    # Initialize PyAudio variables
                    # Note: pyaudio_immediate_task is already initialized in outer scope (line 1749)
                    # Don't re-initialize here to avoid creating a new local variable
                    immediate_pyaudio_stop_event = None
                    pyaudio_first_chunk_sent = asyncio.Event()
                    # pyaudio_immediate_task already exists in outer scope - will be assigned at line 2114
                    keepalive_task = None
                    
                    # Function to send audio_stream_end signal
                    async def send_audio_stream_end_signal():
                        """Send audio_stream_end signal to Gemini Live session"""
                        try:
                            # Check if session is still open before sending
                            if hasattr(session, '_ws'):
                                if hasattr(session._ws, 'close_code') and session._ws.close_code is not None:
                                    close_code = session._ws.close_code
                                    logger.warning(f"⚠️ Session already closed (close_code={close_code}), cannot send audio_stream_end")
                                    return False
                            
                            logger.info("🏁 Sending audio_stream_end signal to process accumulated audio...")
                            try:
                                await session.send(
                                    input=types.LiveClientRealtimeInput()
                                )
                                logger.info("✅ audio_stream_end signal sent successfully")
                                return True
                            except (ConnectionClosedOK, ConnectionClosed) as conn_error:
                                logger.info(f"ℹ️ Session closed during send (may have already processed): {conn_error}")
                                return False
                        except (ConnectionClosedOK, ConnectionClosed) as conn_error:
                            logger.info(f"ℹ️ Connection closed (may be normal if VAD already detected end): {conn_error}")
                            return False
                        except Exception as e:
                            logger.warning(f"⚠️ Failed to send audio_stream_end signal: {e}")
                            return False
                    
                    # CRITICAL FIX: Start receive loop IMMEDIATELY after session creation
                    # The receive loop MUST be actively consuming messages to keep the connection alive
                    # This must happen BEFORE PyAudio to ensure the session stays open
                    async def receive_loop():
                        """Background task to receive messages and keep connection alive"""
                        nonlocal messages_received
                        try:
                            logger.info("🎧 Starting background receive loop...")
                            
                            # Check if session is still open before trying to receive
                            try:
                                if hasattr(session, '_ws'):
                                    if hasattr(session._ws, 'close_code') and session._ws.close_code is not None:
                                        logger.error(f"❌ Session already closed before receive: close_code={session._ws.close_code}")
                                        receive_loop_active.set()
                                        await message_queue.put(None)
                                        return
                                    else:
                                        logger.info(f"✅ Session appears open: close_code={getattr(session._ws, 'close_code', 'None')}, state={getattr(session._ws, 'state', 'unknown')}")
                            except Exception as check_error:
                                logger.warning(f"⚠️ Could not check session state: {check_error}")
                                logger.info("ℹ️ Proceeding anyway - session might still be open")
                            
                            # Start receiving messages using native audio API pattern
                            # CRITICAL: Check session state BEFORE creating iterator
                            if hasattr(session, '_ws'):
                                ws_state = getattr(session._ws, 'state', 'unknown')
                                ws_close_code = getattr(session._ws, 'close_code', None)
                                logger.info(f"🔍 Receive loop: Session state before creating iterator: state={ws_state}, close_code={ws_close_code}")
                                if ws_state in (2, 3) or ws_close_code is not None:
                                    logger.error(f"❌ CRITICAL: Session is already closing/closed before creating receive iterator!")
                                    logger.error(f"❌ state={ws_state}, close_code={ws_close_code}")
                                    receive_loop_active.set()
                                    await message_queue.put(None)
                                    return
                            
                            try:
                                if hasattr(session, '__aiter__'):
                                    receive_iter = session
                                    logger.info("✅ Using session.__aiter__() pattern for receiving messages")
                                else:
                                    receive_iter = session.receive()
                                    logger.info("✅ Using session.receive() pattern for receiving messages")
                                
                                # CRITICAL: Verify session is still open after creating iterator
                                if hasattr(session, '_ws'):
                                    ws_state = getattr(session._ws, 'state', 'unknown')
                                    ws_close_code = getattr(session._ws, 'close_code', None)
                                    if ws_state in (2, 3) or ws_close_code is not None:
                                        logger.error(f"❌ CRITICAL: Session closed immediately after creating iterator!")
                                        logger.error(f"❌ state={ws_state}, close_code={ws_close_code}")
                                        receive_loop_active.set()
                                        await message_queue.put(None)
                                        return
                            except (ConnectionClosedOK, ConnectionClosed) as conn_error:
                                close_code = getattr(conn_error, 'code', None)
                                logger.error(f"❌ Connection already closed when creating receive iterator: code={close_code}, error={conn_error}")
                                receive_loop_active.set()
                                await message_queue.put(None)
                                return
                            except Exception as iter_error:
                                logger.error(f"❌ Failed to create receive iterator: {iter_error}", exc_info=True)
                                receive_loop_active.set()
                                await message_queue.put(None)
                                return
                            
                            # CRITICAL: Set receive_loop_active RIGHT BEFORE entering async for
                            # This signals that the receive loop is ready to consume messages
                            receive_loop_active.set()
                            logger.info("✅ Receive loop is now active and ready to receive messages")
                            
                            # Final check session state RIGHT before entering async for
                            if hasattr(session, '_ws'):
                                ws_state = getattr(session._ws, 'state', 'unknown')
                                ws_close_code = getattr(session._ws, 'close_code', None)
                                logger.info(f"🔍 Receive loop: Final session state check before async for: state={ws_state}, close_code={ws_close_code}")
                                if ws_state in (2, 3) or ws_close_code is not None:
                                    logger.error(f"❌ CRITICAL: Session is already closing/closed when entering async for!")
                                    logger.error(f"❌ state={ws_state}, close_code={ws_close_code}")
                                    await message_queue.put(None)
                                    return
                            
                            logger.info("🔄 Entering async for loop to receive messages...")
                            logger.info("⏳ Waiting for first message from session (this will block until message arrives)...")
                            logger.info("⏳ If session closes before first message, it indicates a configuration or authentication issue")
                            
                            try:
                                async for message in receive_iter:
                                    logger.info(f"📨 RECEIVED MESSAGE! Type: {type(message).__name__}")
                                    messages_received += 1
                                    logger.info(f"📨 Received message #{messages_received} from session: type={type(message).__name__}")
                                    
                                    # Put message in queue for processing
                                    await message_queue.put(message)
                                    logger.info(f"✅ Message #{messages_received} added to queue for processing")
                                    
                                    # Check if session is still open after receiving message
                                    if hasattr(session, '_ws'):
                                        ws_state = getattr(session._ws, 'state', 'unknown')
                                        ws_close_code = getattr(session._ws, 'close_code', None)
                                        if ws_state in (2, 3) or ws_close_code is not None:
                                            logger.warning(f"⚠️ Session is closing/closed after receiving message: state={ws_state}, close_code={ws_close_code}")
                                
                                # When async for loop exits, check if session is still open
                                logger.info("🔄 Async for loop exited (iterator exhausted)")
                                session_still_open = False
                                if hasattr(session, '_ws'):
                                    ws_state = getattr(session._ws, 'state', 'unknown')
                                    ws_close_code = getattr(session._ws, 'close_code', None)
                                    if ws_close_code is None and ws_state == 1:
                                        session_still_open = True
                                        logger.info(f"✅ Session still open after iterator exit (state={ws_state})")
                                
                                if not session_still_open:
                                    logger.info("🔌 Session closed or iterator exhausted - signaling end of stream")
                                    if not receive_loop_active.is_set():
                                        receive_loop_active.set()
                                    await message_queue.put(None)
                                elif use_pyaudio_input:
                                    logger.info("🔄 PyAudio mode: Iterator exhausted but session still open - NOT signaling end")
                                else:
                                    logger.info("🔌 Receive loop ended normally (non-PyAudio mode)")
                                    if not receive_loop_active.is_set():
                                        receive_loop_active.set()
                                    await message_queue.put(None)
                            except (ConnectionClosedOK, ConnectionClosed) as conn_error:
                                close_code = getattr(conn_error, 'code', None)
                                close_reason = getattr(conn_error, 'reason', 'No reason provided')
                                error_str = str(conn_error)
                                
                                logger.error(f"❌ Connection closed in receive loop: code={close_code}, reason={close_reason}")
                                logger.error(f"❌ Error string: {error_str}")
                                logger.error(f"❌ Messages received before close: {messages_received}")
                                
                                if "sent 1000" in error_str.lower() or "received 1000" in error_str.lower():
                                    logger.error(f"❌ CRITICAL: 'sent 1000; received 1000' pattern detected - session closed prematurely")
                                    logger.error(f"❌ This means the WebSocket closed before any messages were exchanged")
                                    logger.error(f"❌ Possible causes:")
                                    logger.error(f"   1. Server rejected session configuration (check tools, system_instruction)")
                                    logger.error(f"   2. Server timed out waiting for audio (audio not sent fast enough)")
                                    logger.error(f"   3. Authentication/authorization issue (check service account permissions)")
                                    logger.error(f"   4. Invalid model name or API endpoint")
                                    logger.error(f"   5. Network/proxy issue causing premature closure")
                                    logger.error(f"❌ DIAGNOSIS: Check if keepalive chunks were sent successfully")
                                    logger.error(f"❌ DIAGNOSIS: Check if PyAudio started and sent first chunk")
                                    logger.error(f"❌ DIAGNOSIS: Check session state immediately after creation")
                                
                                if close_code == 1000:
                                    logger.warning(f"⚠️ Session closed normally (code 1000)")
                                    logger.warning(f"⚠️ Code 1000 = Normal closure, but happened too early (before any messages)")
                                    logger.warning(f"⚠️ This usually means:")
                                    logger.warning(f"   - Server rejected the session configuration")
                                    logger.warning(f"   - Server timed out waiting for audio/data")
                                    logger.warning(f"   - Server closed due to invalid request format")
                                
                                if not receive_loop_active.is_set():
                                    receive_loop_active.set()
                                await message_queue.put(None)
                        except Exception as e:
                            logger.error(f"❌ Error in receive loop: {e}", exc_info=True)
                            if not receive_loop_active.is_set():
                                receive_loop_active.set()
                            await message_queue.put(None)
                    
                    # CRITICAL FIX: Start receive loop IMMEDIATELY after session creation
                    # This MUST happen before PyAudio to ensure the session stays open
                    # The receive loop actively consumes messages, which keeps the WebSocket connection alive
                    # Double-check session state right before starting receive loop
                    session_ok_for_receive = True
                    if hasattr(session, '_ws'):
                        ws_state = getattr(session._ws, 'state', 'unknown')
                        ws_close_code = getattr(session._ws, 'close_code', None)
                        logger.info(f"🔍 Session state before starting receive loop: state={ws_state}, close_code={ws_close_code}")
                        if ws_state in (2, 3) or ws_close_code is not None:
                            logger.error(f"❌ CRITICAL: Session is already closing/closed! Cannot start receive loop.")
                            logger.error(f"❌ This indicates the server rejected the session or closed it prematurely")
                            logger.error(f"❌ Check authentication, permissions, model name, and configuration")
                            session_ok_for_receive = False
                    else:
                        logger.warning(f"⚠️ Cannot check session state - _ws attribute not found")
                    
                    # Start receive loop FIRST (before PyAudio) - this is critical for keeping connection alive
                    if session_ok_for_receive:
                        receive_task = asyncio.create_task(receive_loop())
                        logger.info("✅ Started receive loop task IMMEDIATELY (before PyAudio)")
                        
                        # Wait for receive loop to become active (with short timeout)
                        # This ensures the receive loop is actively waiting for messages before we start PyAudio
                        try:
                            await asyncio.wait_for(receive_loop_active.wait(), timeout=1.0)
                            logger.info("✅ Receive loop is active and waiting for messages - connection should stay open")
                            
                            # CRITICAL: Verify session is still open after receive loop becomes active
                            if hasattr(session, '_ws'):
                                ws_state = getattr(session._ws, 'state', 'unknown')
                                ws_close_code = getattr(session._ws, 'close_code', None)
                                if ws_state in (2, 3) or ws_close_code is not None:
                                    logger.error(f"❌ CRITICAL: Session closed while receive loop was starting!")
                                    logger.error(f"❌ state={ws_state}, close_code={ws_close_code}")
                                    logger.error(f"❌ This means the server closed the connection during initialization")
                                    return  # Exit early - session is closed
                                else:
                                    logger.info(f"✅ Session confirmed open after receive loop activation: state={ws_state}")
                            
                            # Small delay to ensure receive loop is fully ready
                            await asyncio.sleep(0.1)
                            logger.info("✅ Receive loop is ready - proceeding with audio setup")
                        except asyncio.TimeoutError:
                            logger.warning("⚠️ Receive loop did not activate within timeout - checking session state...")
                            # Check if session is still open despite timeout
                            if hasattr(session, '_ws'):
                                ws_state = getattr(session._ws, 'state', 'unknown')
                                ws_close_code = getattr(session._ws, 'close_code', None)
                                if ws_state in (2, 3) or ws_close_code is not None:
                                    logger.error(f"❌ Session closed during receive loop initialization: state={ws_state}, close_code={ws_close_code}")
                                    return  # Exit early - session is closed
                                else:
                                    logger.warning(f"⚠️ Session still open but receive loop didn't activate - continuing anyway")
                    else:
                        logger.error(f"❌ Cannot start receive loop - session is already closed")
                        receive_loop_active.set()
                        await message_queue.put(None)
                        return  # Exit early if session is already closed
                    
                    # CRITICAL: Start continuous keepalive IMMEDIATELY to prevent session closure
                    # This keeps the session alive from the moment it's created until PyAudio is ready
                    # Use very frequent keepalive (50ms) to prevent server timeout
                    if use_pyaudio_input:
                        async def send_continuous_keepalive():
                            """Send keepalive chunks continuously until PyAudio sends first chunk"""
                            try:
                                silence_chunk = b'\x00' * (pyaudio_chunk_size * 2)
                                logger.info("🔄 Starting continuous keepalive (will stop when PyAudio is ready)")
                                keepalive_count = 0
                                while not pyaudio_first_chunk_sent.is_set():
                                    try:
                                        # Check session state before sending
                                        if hasattr(session, '_ws'):
                                            ws_state = getattr(session._ws, 'state', 'unknown')
                                            ws_close_code = getattr(session._ws, 'close_code', None)
                                            if ws_state in (2, 3) or ws_close_code is not None:
                                                logger.warning(f"⚠️ Session closing/closed during keepalive (state={ws_state}, close_code={ws_close_code}), stopping keepalive")
                                                break
                                        
                                        await session.send(
                                            input=types.LiveClientRealtimeInput(
                                                media_chunks=[types.Blob(
                                                    data=silence_chunk,
                                                    mime_type='audio/pcm;rate=16000'
                                                )]
                                            )
                                        )
                                        keepalive_count += 1
                                        # Send every 50ms (more frequent) to prevent server timeout
                                        await asyncio.sleep(0.05)  # 50ms - very frequent
                                    except (ConnectionClosedOK, ConnectionClosed) as conn_error:
                                        logger.warning(f"⚠️ Session closed during keepalive: {conn_error}")
                                        break
                                    except Exception as e:
                                        if "closed" in str(e).lower() or "1000" in str(e):
                                            logger.warning(f"⚠️ Session closed during keepalive: {e}")
                                            break
                                        logger.debug(f"⚠️ Keepalive send failed: {e}")
                                        await asyncio.sleep(0.05)
                                logger.info(f"✅ Continuous keepalive stopped - PyAudio is ready (sent {keepalive_count} keepalive chunks)")
                            except asyncio.CancelledError:
                                logger.info("🛑 Continuous keepalive cancelled")
                            except Exception as e:
                                logger.warning(f"⚠️ Error in continuous keepalive: {e}")
                        
                        keepalive_task = asyncio.create_task(send_continuous_keepalive())
                        logger.info("✅ Started continuous keepalive task (will stop when PyAudio is ready)")
                    
                    # CRITICAL: Start PyAudio AFTER receive loop is active
                    # This ensures the receive loop is already waiting for messages before audio starts
                    if use_pyaudio_input and session_ok_for_receive:
                        # Start PyAudio task AFTER receive loop is active
                        async def start_pyaudio_immediately():
                            try:
                                logger.info("🎤 Starting PyAudio streaming (receive loop is already active)...")
                                await self._stream_pyaudio_to_session(
                                    session=session,
                                    chunk_size=pyaudio_chunk_size,
                                    sample_rate=16000,
                                    channels=1,
                                    stop_event=immediate_pyaudio_stop_event,
                                    first_chunk_sent_event=pyaudio_first_chunk_sent
                                )
                                logger.info("✅ PyAudio streaming completed")
                            except Exception as e:
                                logger.error(f"❌ Error in PyAudio streaming: {e}", exc_info=True)
                                pyaudio_first_chunk_sent.set()
                        
                        # Start PyAudio after receive loop is active
                        pyaudio_immediate_task = asyncio.create_task(start_pyaudio_immediately())
                        logger.info(f"✅ PyAudio streaming task started (task_id={id(pyaudio_immediate_task)})")
                    
                    # CRITICAL: Store reference to send function and session in outer scope
                    # This allows immediate sending when stop_speaking is received, without waiting for monitor
                    # Store in a way that route handler can access (via metadata yield)
                    send_audio_stream_end_callback_ref = {"callback": send_audio_stream_end_signal, "session": session}
                    
                    # Task to monitor user_stopped_speaking_event and send audio_stream_end
                    async def monitor_user_speech():
                        """Monitor for user stopping speech and send audio_stream_end signal"""
                        try:
                            while True:
                                # CRITICAL FIX: Wait for event without timeout to respond immediately
                                # Use a very short timeout (0.1s) to check session state periodically
                                try:
                                    # Wait for event with minimal timeout to respond immediately when set
                                    await asyncio.wait_for(user_stopped_speaking_event.wait(), timeout=0.1)
                                    logger.info("🔔 User stopped speaking event detected, sending audio_stream_end IMMEDIATELY...")
                                    
                                    # CRITICAL: Send audio_stream_end IMMEDIATELY - don't delay
                                    # Check session state first
                                    session_open = True
                                    if hasattr(session, '_ws'):
                                        if hasattr(session._ws, 'close_code') and session._ws.close_code is not None:
                                            logger.warning(f"⚠️ Session already closed (close_code={session._ws.close_code}) when event detected")
                                            session_open = False
                                    
                                    if session_open:
                                        # Send audio_stream_end signal immediately
                                        await send_audio_stream_end_signal()
                                    else:
                                        logger.warning("⚠️ Cannot send audio_stream_end - session is already closed")
                                    
                                    # Clear the event for next time
                                    user_stopped_speaking_event.clear()
                                    logger.info("✅ Event cleared, ready for next speech")
                                except asyncio.TimeoutError:
                                    # Timeout is normal - just check session state and continue
                                    # Check if session is still open
                                    if hasattr(session, '_ws'):
                                        if hasattr(session._ws, 'close_code') and session._ws.close_code is not None:
                                            logger.warning(f"⚠️ Session closed while monitoring (close_code={session._ws.close_code})")
                                            break  # Exit monitor if session is closed
                                    continue
                        except asyncio.CancelledError:
                            logger.info("🛑 User speech monitor cancelled")
                        except Exception as e:
                            logger.error(f"❌ Error in user speech monitor: {e}", exc_info=True)
                    
                    # Start user speech monitor (only if event is provided and PyAudio is enabled)
                    # speech_monitor_task will be set in outer scope
                    if user_stopped_speaking_event and use_pyaudio_input:
                        # We'll set this in the outer scope where audio_task is created
                        pass  # Will be set below
                    
                    # NOTE: Receive loop is already defined and started above (around line 1870-2002)
                    # Do NOT define or start it again here - that would cause concurrency errors
                    logger.info("✅ Session ready for audio streaming")
                    
                    # Yield session_ready message with callbacks for route handler
                    yield (None, None, {
                        "status": "session_ready",
                        "user_stopped_speaking_event": user_stopped_speaking_event,
                        "send_audio_stream_end_callback": send_audio_stream_end_signal
                    })
                    logger.info("✅ Yielded session_ready message with callbacks")
                    
                    # NOTE: PyAudio is already started earlier (before receive loop) to prevent session closure
                    # No need to start it again here
                    if use_pyaudio_input:
                        logger.info("ℹ️ PyAudio streaming already started earlier (before receive loop) - skipping duplicate start")
                    
                    # Track when audio_stream_end is sent (shared between monitor and handle_tool_calls)
                    audio_stream_end_sent_time = None
                    
                    # Start user speech monitor if event is available (for both PyAudio and Queue input)
                    # This is needed to handle "stop_speaking" signals from the client
                    logger.info(f"🔍 Checking monitor conditions: user_stopped_speaking_event={user_stopped_speaking_event is not None}, use_pyaudio={use_pyaudio_input}")
                    if user_stopped_speaking_event:
                        # Capture the event in closure to ensure we're monitoring the right one
                        monitor_event = user_stopped_speaking_event
                        logger.info(f"🎯 Starting monitor for event: {id(monitor_event)} (Any mode)")
                        
                        async def monitor_user_speech():
                            """Monitor for user stopping speech and send audio_stream_end signal immediately"""
                            nonlocal audio_stream_end_sent_time
                            try:
                                logger.info(f"🎯 Monitor task started, waiting on event: {id(monitor_event)}")
                                # CRITICAL: Wait for event directly (no polling) - this is more efficient
                                # The event will be set immediately when user stops speaking
                                while True:
                                    await monitor_event.wait()
                                    logger.info("🔔 User stopped speaking event detected, sending audio_stream_end IMMEDIATELY...")
                                    
                                    # CRITICAL: Send audio_stream_end immediately when event is detected
                                    # No polling delay - event.wait() blocks until event is set
                                    logger.info("🚀 Attempting to send audio_stream_end signal immediately...")
                                    success = await send_audio_stream_end_signal()
                                    # CRITICAL: Track when audio_stream_end was sent so handle_tool_calls can wait longer
                                    audio_stream_end_sent_time = asyncio.get_event_loop().time()
                                    if success:
                                        logger.info(f"✅ audio_stream_end sent successfully at {audio_stream_end_sent_time}, handle_tool_calls will wait up to 60s for response")
                                    else:
                                        logger.info(f"ℹ️ audio_stream_end send returned False (session may be closed or VAD already detected), but marking time for timeout logic")
                                        # Mark as sent anyway so timeout logic works
                                        logger.info(f"⏳ Will wait for response - API may have already detected end of speech via VAD")
                                    
                                    # Clear the event for next time and wait again
                                    monitor_event.clear()
                                    logger.info("✅ Event cleared, ready for next speech")
                            except asyncio.CancelledError:
                                logger.info("🛑 User speech monitor cancelled")
                            except Exception as e:
                                logger.error(f"❌ Error in user speech monitor: {e}", exc_info=True)
                        
                        speech_monitor_task = asyncio.create_task(monitor_user_speech())
                        logger.info("✅ User speech monitor started for Any mode")
                        logger.info(f"✅ Monitor task created: {speech_monitor_task}, done={speech_monitor_task.done()}")
                        # Verify monitor task is actually running
                        await asyncio.sleep(0.1)  # Give it a moment to start
                        if speech_monitor_task.done():
                            logger.error(f"❌ CRITICAL: Monitor task completed immediately! This should not happen.")
                            try:
                                await speech_monitor_task  # Get the exception if any
                            except Exception as monitor_err:
                                logger.error(f"❌ Monitor task error: {monitor_err}", exc_info=True)
                        else:
                            logger.info(f"✅ Monitor task is running (not done)")
                    else:
                        if not user_stopped_speaking_event:
                            logger.warning("⚠️ user_stopped_speaking_event is None, monitor will not start")
                        if not use_pyaudio_input:
                            logger.info("ℹ️ PyAudio not enabled, monitor not needed")
                    
                    # Task to handle tool calls and process messages from queue
                    async def handle_tool_calls():
                        """Handle function calling from Gemini - processes messages from receive queue"""
                        nonlocal messages_received
                        # Access audio_stream_end_sent_time from outer scope (set by monitor task)
                        try:
                            logger.info("🎧 Starting to process messages from queue...")
                            
                            # Process messages from the queue (populated by background receive loop)
                            while True:
                                try:
                                    # Get message from queue (with timeout to check if receive loop is still active)
                                    # In PyAudio mode, use longer timeout to allow for user input
                                    # CRITICAL: After audio_stream_end is sent, wait longer for response (up to 60 seconds)
                                    base_timeout = 5.0 if use_pyaudio_input else 1.0
                                    if audio_stream_end_sent_time:
                                        # Calculate time since audio_stream_end was sent
                                        time_since_end = asyncio.get_event_loop().time() - audio_stream_end_sent_time
                                        # If less than 60 seconds since audio_stream_end, wait longer
                                        if time_since_end < 60.0:
                                            timeout = 10.0  # Wait 10 seconds per check after audio_stream_end
                                        else:
                                            # More than 60 seconds - use normal timeout
                                            timeout = base_timeout
                                    else:
                                        timeout = base_timeout
                                    
                                    try:
                                        message = await asyncio.wait_for(message_queue.get(), timeout=timeout)
                                    except asyncio.TimeoutError:
                                        # Timeout in PyAudio mode is normal - no messages yet, but session should stay alive
                                        if use_pyaudio_input:
                                            # Check if session is still open
                                            if hasattr(session, '_ws'):
                                                close_code = getattr(session._ws, 'close_code', None)
                                                if close_code is not None:
                                                    logger.warning(f"⚠️ Session closed during wait: close_code={close_code}")
                                                    break
                                            # Session still open, continue waiting
                                            continue
                                        else:
                                            # Non-PyAudio mode: timeout means no more messages
                                            break
                                    
                                    # None signals end of stream
                                    if message is None:
                                        logger.info("🔌 Receive loop ended, received None signal")
                                        # CRITICAL: In PyAudio mode, check if session is still open before exiting
                                        # The session should stay alive for user input even if receive loop ends
                                        if use_pyaudio_input:
                                            # Check if session is actually still open
                                            session_still_open = False
                                            if hasattr(session, '_ws'):
                                                close_code = getattr(session._ws, 'close_code', None)
                                                ws_state = getattr(session._ws, 'state', 'unknown')
                                                if close_code is None and ws_state == 1:
                                                    session_still_open = True
                                                    logger.info("🔄 PyAudio mode: Receive loop ended but session still open - continuing to wait...")
                                                    logger.info("🔄 Will continue waiting for user to speak...")
                                            
                                            if session_still_open:
                                                # Session still open, continue waiting for messages
                                                # Don't break - keep the loop alive
                                                continue
                                            else:
                                                logger.warning(f"⚠️ Session actually closed: close_code={getattr(session._ws, 'close_code', 'unknown') if hasattr(session, '_ws') else 'unknown'}")
                                                break
                                        else:
                                            # Non-PyAudio mode: exit normally
                                            logger.info("🔌 Non-PyAudio mode: Exiting message processing")
                                            break
                                    
                                    logger.debug(f"📨 Processing message: type={type(message).__name__}, has_audio={hasattr(message, 'audio') and message.audio}, has_text={hasattr(message, 'text') and message.text}, has_tool_call={hasattr(message, 'tool_call') and message.tool_call}")
                                    
                                    # Handle tool calls
                                    if hasattr(message, 'tool_call') and message.tool_call:
                                        if hasattr(message.tool_call, 'function_calls') and message.tool_call.function_calls:
                                            for function_call in message.tool_call.function_calls:
                                                try:
                                                    function_name = function_call.name if hasattr(function_call, 'name') else None
                                                    function_args = function_call.args if hasattr(function_call, 'args') else {}
                                                    function_id = function_call.id if hasattr(function_call, 'id') else None
                                                    
                                                    # Handle dict format
                                                    if isinstance(function_call, dict):
                                                        function_name = function_call.get('name')
                                                        function_args = function_call.get('args', {})
                                                        function_id = function_call.get('id')
                                                    
                                                    logger.info(f"🔧 Tool call: {function_name} with args: {function_args}")
                                                    
                                                    if function_name == "search_knowledge_base":
                                                        query = function_args.get("query", "") if isinstance(function_args, dict) else ""
                                                        if query:
                                                            logger.info(f"🔍 RAG: Executing search_knowledge_base for query: {query[:100]}...")
                                                            # Execute RAG search using existing RAG
                                                            result = search_knowledge_base(query)
                                                            logger.info(f"✅ RAG: Retrieved context ({len(result)} chars) for query: {query[:50]}...")
                                                            
                                                            # Send tool response back to model
                                                            # Try different response formats based on API version
                                                            try:
                                                                # Try new API format first
                                                                if hasattr(session, 'send_tool_response'):
                                                                    await session.send_tool_response(
                                                                        function_responses=types.FunctionResponse(
                                                                            name=function_name,
                                                                            response={"result": result},
                                                                            id=function_id
                                                                        )
                                                                    )
                                                                    logger.info(f"✅ RAG: Tool response sent using send_tool_response()")
                                                                else:
                                                                    # Fallback: send as client content
                                                                    logger.warning("⚠️ send_tool_response not available, trying alternative method")
                                                                    await session.send_client_content(
                                                                        tool_response=types.FunctionResponse(
                                                                            name=function_name,
                                                                            response={"result": result},
                                                                            id=function_id
                                                                        )
                                                                    )
                                                                    logger.info(f"✅ RAG: Tool response sent using send_client_content()")
                                                            except Exception as tool_err:
                                                                logger.error(f"❌ Error sending tool response: {tool_err}", exc_info=True)
                                                                # Continue anyway - the model might still work
                                                except Exception as e:
                                                    logger.error(f"Error handling tool call: {e}", exc_info=True)
                                    
                                    # Handle audio output - simple pattern: message.data (from working example)
                                    audio_data = None
                                    
                                    # Try simple format first: message.data (from working example)
                                    if hasattr(message, 'data') and message.data:
                                        audio_data = message.data
                                        logger.info(f"✅ Found audio in message.data: {len(audio_data)} bytes")
                                    
                                    # Fallback to other formats
                                    if audio_data is None and hasattr(message, 'audio') and message.audio:
                                        if isinstance(message.audio, bytes):
                                            audio_data = message.audio
                                        elif hasattr(message.audio, 'data'):
                                            audio_data = message.audio.data
                                    
                                    # Try server_content format as last resort
                                    if audio_data is None and hasattr(message, 'server_content') and message.server_content:
                                        if hasattr(message.server_content, 'model_turn') and message.server_content.model_turn:
                                            if hasattr(message.server_content.model_turn, 'parts') and message.server_content.model_turn.parts:
                                                for part in message.server_content.model_turn.parts:
                                                    if hasattr(part, 'inline_data') and part.inline_data:
                                                        if hasattr(part.inline_data, 'data'):
                                                            audio_data = part.inline_data.data
                                                            logger.info(f"✅ Found audio in server_content format: {len(audio_data)} bytes")
                                                            break
                                    
                                    if audio_data:
                                        # Yield audio chunk (PCM format from Gemini Live API)
                                            # Convert PCM to WAV for browser compatibility
                                            # Gemini Live API returns PCM at 24kHz, mono, 16-bit
                                            sample_rate = 24000
                                            channels = 1
                                            sample_width = 2
                                            byte_rate = sample_rate * channels * sample_width
                                            block_align = channels * sample_width
                                            bits_per_sample = sample_width * 8
                                            
                                            wav_buffer = io.BytesIO()
                                            wav_buffer.write(b'RIFF')
                                            wav_buffer.write(struct.pack('<I', 36 + len(audio_data)))
                                            wav_buffer.write(b'WAVEfmt ')
                                            wav_buffer.write(struct.pack('<IHHIIHH', 16, 1, channels, sample_rate, byte_rate, block_align, bits_per_sample))
                                            wav_buffer.write(b'data')
                                            wav_buffer.write(struct.pack('<I', len(audio_data)))
                                            wav_buffer.write(audio_data)
                                            
                                            wav_bytes = wav_buffer.getvalue()
                                            # Yield as WAV for browser auto-play
                                            yield (None, wav_bytes, {"is_transcription": False, "audio_format": "wav"})
                                    
                                    # Handle text output (for logging/display) - check multiple formats
                                    text_content = None
                                    
                                    # Try native audio API format first: message.server_content.model_turn.parts[0].text
                                    if hasattr(message, 'server_content') and message.server_content:
                                        if hasattr(message.server_content, 'model_turn') and message.server_content.model_turn:
                                            if hasattr(message.server_content.model_turn, 'parts') and message.server_content.model_turn.parts:
                                                for part in message.server_content.model_turn.parts:
                                                    if hasattr(part, 'text') and part.text:
                                                        text_content = part.text
                                                        logger.info(f"✅ Found text in native API format: {text_content[:100]}...")
                                                        break
                                    
                                    # Fallback to old API format
                                    if text_content is None and hasattr(message, 'text') and message.text:
                                        text_content = message.text
                                    
                                    if text_content:
                                        yield (text_content, None, {"is_transcription": False})
                                        
                                except asyncio.TimeoutError:
                                    # Timeout is normal - check if we should continue waiting
                                    # CRITICAL: After audio_stream_end, wait longer even if receive_task is done
                                    if receive_task.done():
                                        # Check if audio_stream_end was sent recently
                                        if audio_stream_end_sent_time:
                                            time_since_end = asyncio.get_event_loop().time() - audio_stream_end_sent_time
                                            if time_since_end < 60.0:
                                                # audio_stream_end was sent less than 60s ago - keep waiting
                                                logger.info(f"⏳ Receive task done but audio_stream_end was sent {time_since_end:.1f}s ago - continuing to wait for response (up to 60s total)")
                                                # Check if session is still open
                                                if hasattr(session, '_ws'):
                                                    close_code = getattr(session._ws, 'close_code', None)
                                                    if close_code is not None:
                                                        logger.warning(f"⚠️ Session closed (close_code={close_code}), ending message processing")
                                                        break
                                                # Session still open, continue waiting
                                                continue
                                            else:
                                                logger.info(f"⏰ More than 30s since audio_stream_end, ending message processing")
                                                break
                                        else:
                                            # No audio_stream_end sent - normal exit
                                            logger.info("🔌 Receive task completed, ending message processing")
                                            break
                                    # Continue waiting for messages
                                    continue
                        except Exception as e:
                            # Handle connection closed or other errors gracefully
                            error_type = type(e).__name__
                            error_msg = str(e)
                            logger.info(f"🔌 handle_tool_calls exception: type={error_type}, message={error_msg}, messages_received={messages_received}")
                            
                            if "ConnectionClosed" in error_type or "ConnectionClosedOK" in error_type:
                                logger.info(f"🔌 WebSocket connection closed: {e}")
                                # Check if we processed any messages - if not, this is unexpected
                                if messages_received == 0:
                                    logger.warning(f"⚠️ Connection closed before receiving any messages - this is unexpected for a realtime audio session")
                                else:
                                    logger.info(f"🔌 Connection closed after receiving {messages_received} messages - this is expected when session ends")
                                # Don't re-raise - just stop receiving, the loop will exit naturally
                                return  # Exit the generator function
                            else:
                                logger.error(f"❌ Error in handle_tool_calls: {e}", exc_info=True)
                                raise
                    
                    # Task to send audio input to session
                    async def send_audio_input():
                        # Capture audio_debugger from outer scope
                        nonlocal audio_debugger
                        if audio_input_queue:
                            # Helper function to convert WebM/Opus to PCM (optimized for speed)
                            def convert_audio_to_pcm_sync(audio_bytes: bytes, input_format: str = "webm") -> Optional[bytes]:
                                """Convert audio from WebM/Opus to PCM format (16kHz, mono, 16-bit) - FAST"""
                                try:
                                    # CRITICAL: WebM fragments from MediaRecorder are incomplete and can't be converted individually
                                    # Only try to convert if we have a reasonable amount of data
                                    # MediaRecorder sends fragments that need to be accumulated to form a complete WebM file
                                    if len(audio_bytes) < 500:
                                        # Very small chunks are likely fragments - skip them
                                        logger.debug(f"⚠️ Chunk too small ({len(audio_bytes)} bytes) - likely WebM fragment, skipping")
                                        return None
                                    
                                    # Check if it looks like a valid WebM file (has header)
                                    if input_format == "webm":
                                        if not audio_bytes.startswith(b'\x1a\x45\xdf\xa3'):
                                            # Doesn't have WebM header - might be a fragment
                                            logger.warning(f"⚠️ WebM chunk doesn't have proper header - first bytes: {audio_bytes[:8].hex() if len(audio_bytes) >= 8 else 'too_short'}")
                                            # Try anyway - might still work with ffmpeg
                                        else:
                                            logger.debug(f"✅ WebM header detected: {audio_bytes[:4].hex()}")
                                    
                                    # Try to load audio - use different methods for better compatibility
                                    audio = None
                                    
                                    # Method 1: Try ffmpeg directly for WebM/Opus FIRST (most reliable)
                                    if input_format == "webm":
                                        try:
                                            logger.info(f"🔄 Using ffmpeg for WebM conversion (input: {len(audio_bytes)} bytes)...")
                                            
                                            # CRITICAL FIX: Write to temporary file instead of stdin for better WebM handling
                                            # MediaRecorder WebM chunks sometimes need file-based processing
                                            with tempfile.NamedTemporaryFile(delete=False, suffix='.webm') as temp_input:
                                                temp_input.write(audio_bytes)
                                                temp_input_path = temp_input.name
                                            
                                            try:
                                                # Use ffmpeg to convert WebM to raw PCM (16kHz, mono, 16-bit)
                                                # Add flags to handle fragmented/incomplete WebM files
                                                ffmpeg_cmd = [
                                                    "ffmpeg",
                                                    "-fflags", "+genpts",    # Generate PTS for incomplete files
                                                    "-err_detect", "ignore",  # Ignore errors and try to decode
                                                    "-i", temp_input_path,  # Read from temp file (more reliable than stdin)
                                                    "-f", "s16le",           # PCM signed 16-bit little-endian
                                                    "-ar", "16000",          # Sample rate 16kHz
                                                    "-ac", "1",              # Mono
                                                    "-loglevel", "error",    # Only show errors
                                                    "-y",                    # Overwrite output
                                                    "pipe:1"                 # Write to stdout
                                                ]
                                                
                                                process = subprocess.Popen(
                                                    ffmpeg_cmd,
                                                    stdout=subprocess.PIPE,
                                                    stderr=subprocess.PIPE
                                                )
                                                
                                                stdout, stderr = process.communicate(timeout=10)
                                                
                                                if process.returncode == 0 and len(stdout) > 0:
                                                    logger.info(f"✅ ffmpeg conversion successful: {len(audio_bytes)} bytes WebM → {len(stdout)} bytes PCM")
                                                    return stdout  # Return PCM directly
                                                else:
                                                    error_msg = stderr.decode('utf-8', errors='ignore') if stderr else "Unknown error"
                                                    logger.error(f"❌ ffmpeg conversion failed: returncode={process.returncode}")
                                                    logger.error(f"❌ ffmpeg stderr: {error_msg[:500]}")  # Limit length
                                                    logger.error(f"❌ Input size: {len(audio_bytes)} bytes, output size: {len(stdout)} bytes")
                                                    # Fall through to pydub
                                            finally:
                                                # Clean up temp file
                                                try:
                                                    os.unlink(temp_input_path)
                                                except Exception:
                                                    pass
                                        
                                        except FileNotFoundError:
                                            logger.error(f"❌ ffmpeg not found in PATH")
                                            logger.error(f"❌ CRITICAL: ffmpeg is required for WebM audio conversion!")
                                            logger.error(f"❌ Install ffmpeg on Windows:")
                                            logger.error(f"❌   1. Download from: https://www.gyan.dev/ffmpeg/builds/")
                                            logger.error(f"❌   2. Or use: winget install ffmpeg")
                                            logger.error(f"❌   3. Or use: chocolatey install ffmpeg")
                                            logger.error(f"❌   4. Add ffmpeg to your PATH environment variable")
                                            logger.error(f"❌ Trying pydub fallback (which also requires ffmpeg)...")
                                        except subprocess.TimeoutExpired:
                                            logger.error(f"❌ ffmpeg conversion timed out after 10s - trying pydub")
                                            try:
                                                process.kill()
                                            except:
                                                pass
                                        except Exception as ffmpeg_error:
                                            logger.error(f"❌ ffmpeg error ({type(ffmpeg_error).__name__}): {ffmpeg_error} - trying pydub")
                                    
                                    # Method 2: Try pydub (requires ffmpeg)
                                    try:
                                        logger.info(f"🔄 Trying pydub conversion (format: {input_format})...")
                                        audio = AudioSegment.from_file(
                                            io.BytesIO(audio_bytes),
                                            format=input_format
                                        )
                                        logger.info(f"✅ Successfully loaded with pydub as {input_format}")
                                    except Exception as e1:
                                        logger.warning(f"⚠️ pydub failed to load as {input_format}: {type(e1).__name__}: {e1}")
                                        # Method 3: Try auto-detect with pydub
                                        try:
                                            logger.info(f"🔄 Trying pydub auto-detect...")
                                            audio = AudioSegment.from_file(io.BytesIO(audio_bytes))
                                            logger.info(f"✅ Successfully loaded with pydub auto-detect")
                                        except Exception as e2:
                                            logger.error(f"❌ All pydub conversion methods failed:")
                                            logger.error(f"❌   Format '{input_format}': {type(e1).__name__}: {e1}")
                                            logger.error(f"❌   Auto-detect: {type(e2).__name__}: {e2}")
                                            
                                            # Check if it's a FileNotFoundError (ffmpeg missing)
                                            if isinstance(e1, FileNotFoundError) or isinstance(e2, FileNotFoundError):
                                                logger.error(f"❌ CRITICAL: ffmpeg is not installed or not in PATH!")
                                                logger.error(f"❌ pydub requires ffmpeg to convert audio files.")
                                                logger.error(f"❌ Please install ffmpeg:")
                                                logger.error(f"❌   Windows: Download from https://www.gyan.dev/ffmpeg/builds/")
                                                logger.error(f"❌   Or: winget install ffmpeg")
                                                logger.error(f"❌   Or: choco install ffmpeg")
                                                logger.error(f"❌   Then add to PATH and restart the server")
                                            
                                            raise e1  # Re-raise original error
                                    
                                    if audio is None:
                                        logger.error(f"❌ Failed to load audio - audio is None")
                                        return None
                                    
                                    # Convert to PCM: 16kHz, mono, 16-bit (chained operations for speed)
                                    audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
                                    
                                    # Export as raw PCM (fastest format - no encoding overhead)
                                    pcm_buffer = io.BytesIO()
                                    audio.export(pcm_buffer, format="raw", codec=None)  # No codec = raw PCM
                                    pcm_data = pcm_buffer.getvalue()
                                    
                                    if len(pcm_data) == 0:
                                        logger.warning(f"⚠️ Conversion produced empty PCM data")
                                        return None
                                    
                                    logger.info(f"✅ Successfully converted {len(audio_bytes)} bytes WebM to {len(pcm_data)} bytes PCM")
                                    
                                    # DEBUG: Save processed audio (PCM)
                                    if audio_debugger:
                                        # Use a simple counter for processed chunks
                                        if not hasattr(convert_audio_to_pcm_sync, '_processed_counter'):
                                            convert_audio_to_pcm_sync._processed_counter = 0
                                        convert_audio_to_pcm_sync._processed_counter += 1
                                        audio_debugger.save_input_processed(
                                            audio_bytes=pcm_data,
                                            chunk_index=convert_audio_to_pcm_sync._processed_counter,
                                            metadata={
                                                "original_size": len(audio_bytes),
                                                "original_format": input_format,
                                                "sample_rate": 16000,
                                                "channels": 1,
                                                "bits_per_sample": 16
                                            },
                                            format="pcm"
                                        )
                                    
                                    return pcm_data
                                    
                                except Exception as e:
                                    # Log the error with full details for debugging
                                    logger.error(f"❌ Audio conversion failed: {type(e).__name__}: {e}")
                                    logger.error(f"❌ Chunk size: {len(audio_bytes)} bytes, format: {input_format}")
                                    logger.error(f"❌ First 20 bytes: {audio_bytes[:20].hex() if len(audio_bytes) >= 20 else 'too_short'}")
                                    import traceback
                                    logger.error(f"❌ Conversion traceback:\n{traceback.format_exc()}")
                                    # Return None to skip invalid chunks - DON'T send raw bytes as PCM!
                                    return None
                        
                        last_is_final = False
                        last_audio_time = asyncio.get_event_loop().time()
                        silence_timeout = 0.8  # Reduced from 2.0 to 0.8 seconds for faster response
                        end_signal_sent = False  # Track if we've already sent the end signal
                        should_process_due_to_silence = False  # Flag to trigger processing when silence is detected
                        
                        # CRITICAL FIX: Accumulate ALL WebM fragments until recording ends
                        # MediaRecorder sends fragments that can't be converted individually
                        # We need to accumulate ALL chunks until final=True, then convert and send
                        webm_buffer = bytearray()  # Buffer to accumulate ALL WebM fragments
                        accumulated_chunks = 0  # Track how many chunks we've accumulated
                        
                        logger.debug("🎤 Audio input sender task started, waiting for audio chunks...")
                        logger.debug(f"🎤 Initial queue size: {audio_input_queue.qsize()}")
                        chunk_count = 0
                        
                        # Task to send end signal after silence timeout (only once)
                        async def send_end_after_silence():
                            nonlocal end_signal_sent, last_audio_time, webm_buffer, accumulated_chunks, should_process_due_to_silence
                            while True:
                                await asyncio.sleep(0.5)  # Check every 500ms
                                current_time = asyncio.get_event_loop().time()
                                silence_duration = current_time - last_audio_time
                                
                                # Only send if we haven't sent it yet and silence timeout has passed
                                if not end_signal_sent and not last_is_final and silence_duration >= silence_timeout:
                                    # CRITICAL: If we have accumulated audio, set flag to trigger processing
                                    if len(webm_buffer) > 0:
                                        logger.debug(f"🔇 Silence detected ({silence_duration:.2f}s) with {len(webm_buffer)} bytes accumulated - setting processing flag...")
                                        should_process_due_to_silence = True  # Set flag to trigger processing in main loop
                                    else:
                                        logger.debug(f"🔇 Silence detected ({silence_duration:.2f}s) - will trigger processing")
                                        # Silence will trigger processing in main loop via should_process_due_to_silence flag
                                
                                # If new audio arrives after sending end signal, reset the flag
                                if end_signal_sent and (current_time - last_audio_time) < 0.1:
                                    # New audio arrived very recently, reset
                                    end_signal_sent = False
                                    logger.info(f"🔄 New audio detected, resetting end signal flag")
                        
                        # Start silence detection task
                        silence_task = asyncio.create_task(send_end_after_silence())
                        
                        try:
                            while True:
                                try:
                                    # Initialize variables
                                    audio_bytes = None
                                    is_final = False
                                    queue_item = None
                                    should_process = False
                                    
                                    # Check for silence-triggered processing first (before waiting for queue)
                                    if should_process_due_to_silence and len(webm_buffer) > 0:
                                        logger.debug(f"🎯 Silence flag set - processing accumulated audio ({len(webm_buffer)} bytes)...")
                                        should_process_due_to_silence = False  # Reset flag
                                        # Process accumulated audio directly - no queue item needed
                                        audio_bytes = None
                                        is_final = True
                                        should_process = True
                                        logger.info(f"🎯 Processing due to silence - accumulated {len(webm_buffer)} bytes")
                                    else:
                                        # Wait for audio chunk with timeout to periodically check silence flag
                                        queue_size_before = audio_input_queue.qsize()
                                        logger.debug(f"⏳ Waiting for audio chunk from queue (size: {queue_size_before})...")
                                        try:
                                            queue_item = await asyncio.wait_for(audio_input_queue.get(), timeout=0.5)
                                        except asyncio.TimeoutError:
                                            # Timeout - check if we should process due to silence
                                            if should_process_due_to_silence and len(webm_buffer) > 0:
                                                logger.debug(f"🎯 Silence flag detected during timeout check - processing accumulated audio ({len(webm_buffer)} bytes)...")
                                                should_process_due_to_silence = False  # Reset flag
                                                audio_bytes = None
                                                is_final = True
                                                should_process = True
                                                logger.info(f"🎯 Processing due to silence (timeout) - accumulated {len(webm_buffer)} bytes")
                                            else:
                                                continue  # Continue waiting
                                        
                                        # Only process queue_item if we actually got one
                                        if queue_item is not None:
                                            chunk_count += 1
                                            # Safe logging that handles None and tuple cases
                                            if isinstance(queue_item, tuple):
                                                item_size = len(queue_item[0]) if queue_item[0] is not None else 0
                                            else:
                                                item_size = len(queue_item) if queue_item is not None else 0
                                            logger.debug(f"📥 Received audio chunk #{chunk_count} from queue: type={type(queue_item).__name__}, size={item_size}, queue_size_after={audio_input_queue.qsize()}")
                                            
                                            # Handle both tuple (audio_bytes, is_final) and plain audio_bytes
                                            if isinstance(queue_item, tuple):
                                                audio_bytes, is_final = queue_item
                                                
                                                # CRITICAL FIX: Handle final marker (None, True) from audio_final message
                                                if audio_bytes is None and is_final:
                                                    logger.info(f"🎯 Received final marker (None, True) - processing accumulated audio")
                                                    is_final = True
                                                    audio_bytes = None  # Will use accumulated buffer
                                                    should_process = True
                                            else:
                                                audio_bytes = queue_item
                                                is_final = False
                                            
                                            # Update last audio time for silence detection and reset end signal flag (only if we got actual audio)
                                            if audio_bytes is not None:
                                                last_audio_time = asyncio.get_event_loop().time()
                                                if end_signal_sent:
                                                    end_signal_sent = False  # Reset if new audio arrives
                                                    logger.info(f"🔄 New audio detected, resetting end signal flag")
                                                
                                                # Reset silence flag if new audio arrives
                                                if should_process_due_to_silence:
                                                    should_process_due_to_silence = False
                                                    logger.debug(f"🔄 New audio chunk received, canceling silence-triggered processing")
                                            
                                            logger.debug(f"📦 Processing audio chunk #{chunk_count}: bytes={len(audio_bytes) if audio_bytes else 0}, final={is_final}, is_final_marker={audio_bytes is None and is_final}")
                                            
                                            # Handle final marker (None, True) - skip to processing
                                            if audio_bytes is None and is_final:
                                                # Final marker received - process accumulated audio
                                                should_process = True
                                                logger.info(f"🎯 Final marker received - will process accumulated audio ({len(webm_buffer)} bytes)")
                                            else:
                                                # Skip very small chunks (likely invalid/incomplete)
                                                if audio_bytes and len(audio_bytes) < 50:
                                                    logger.debug(f"⚠️ Skipping very small chunk #{chunk_count} ({len(audio_bytes)} bytes) - likely invalid")
                                                    continue
                                                
                                                if audio_bytes:
                                                    # CRITICAL FIX: Accumulate ALL chunks until recording ends
                                                    # Don't try to convert individual fragments - they're incomplete
                                                    webm_buffer.extend(audio_bytes)
                                                    accumulated_chunks += 1
                                                    logger.debug(f"📦 Accumulating chunk #{accumulated_chunks}: {len(audio_bytes)} bytes (total buffer: {len(webm_buffer)} bytes)")
                                                
                                                # Check if we should process: either final=True OR silence detected with accumulated audio
                                                # Also process if we have enough audio accumulated (to reduce latency)
                                                if is_final:
                                                    should_process = True
                                                    logger.info(f"🎯 Final chunk received - will process accumulated audio")
                                                elif len(webm_buffer) > 10000:  # Process if we have >10KB accumulated (reduces latency)
                                                    should_process = True
                                                    logger.info(f"🎯 Enough audio accumulated ({len(webm_buffer)} bytes) - processing now for lower latency")
                                    
                                    # Check if we should process accumulated audio
                                    if not should_process:
                                        continue  # Keep accumulating - don't process yet
                                    
                                    # Recording ended or silence detected - send audio to Gemini Live API
                                    if len(webm_buffer) == 0:
                                        logger.warning(f"⚠️ No audio accumulated, skipping")
                                        continue
                                    
                                    try:
                                        logger.info(f"🎯 Processing accumulated WebM ({len(webm_buffer)} bytes, {accumulated_chunks} chunks)...")
                                        
                                        # Use accumulated buffer
                                        webm_audio = bytes(webm_buffer)
                                        buffer_size = len(webm_buffer)
                                        
                                        # DEBUG: Save accumulated buffer before processing
                                        if audio_debugger:
                                            if not hasattr(send_audio_input, '_buffer_counter'):
                                                send_audio_input._buffer_counter = 0
                                            send_audio_input._buffer_counter += 1
                                            audio_debugger.save_accumulated_buffer(
                                                buffer=webm_audio,
                                                buffer_index=send_audio_input._buffer_counter,
                                                metadata={
                                                    "accumulated_chunks": accumulated_chunks,
                                                    "total_bytes": buffer_size
                                                },
                                                format="webm"
                                            )
                                        
                                        webm_buffer.clear()  # Clear buffer
                                        accumulated_chunks = 0
                                        
                                        # Convert WebM to PCM for Gemini Live API
                                        pcm_audio = convert_audio_to_pcm_sync(webm_audio, "webm")
                                        
                                        if pcm_audio:
                                            logger.info(f"✅ Converted to PCM: {len(pcm_audio)} bytes")
                                            
                                            # Send audio to Gemini Live API
                                            # CRITICAL: Use LiveClientRealtimeInput to send audio chunks
                                            await session.send(
                                                input=types.LiveClientRealtimeInput(
                                                    media_chunks=[types.Blob(
                                                        data=pcm_audio,
                                                        mime_type='audio/pcm;rate=16000'
                                                    )]
                                                )
                                            )
                                            
                                            # Send end of audio stream
                                            # CRITICAL: Send empty LiveClientRealtimeInput to signal end of user turn
                                            await session.send(
                                                input=types.LiveClientRealtimeInput()
                                            )
                                            logger.info(f"✅ Audio sent to Gemini Live API")
                                        else:
                                            logger.warning(f"⚠️ Audio conversion failed, skipping")
                                        
                                        # Signal end of audio stream
                                        if not last_is_final:
                                            logger.info(f"🏁 Processing complete (sent: {buffer_size} bytes)")
                                            last_is_final = True
                                            end_signal_sent = True
                                    
                                    except Exception as send_error:
                                        logger.error(f"❌ Error processing audio: {send_error}", exc_info=True)
                                
                                except asyncio.CancelledError:
                                    # Don't shutdown executor - it's shared and reused
                                    break
                                except Exception as e:
                                    # Improved error handling - log errors instead of silently ignoring
                                    logger.error(f"❌ Error in audio sender loop: {type(e).__name__}: {e}", exc_info=True)
                                    # Continue processing - don't break on individual errors
                                    pass
                        finally:
                            # Cancel silence detection task
                            silence_task.cancel()
                            try:
                                await silence_task
                            except asyncio.CancelledError:
                                pass
                            
                
                # Start audio processing and tool call handling concurrently
                pyaudio_stop_event = None  # Initialize stop event variable
                
                if use_pyaudio_input:
                    # Use PyAudio for direct microphone input
                    logger.info(f"🎤 Using PyAudio microphone input (chunk_size={pyaudio_chunk_size})")
                    
                    # Create stop event for PyAudio streaming
                    pyaudio_stop_event = asyncio.Event()
                    
                    # Helper function to check if session connection is still open
                    def is_session_open():
                        """Check if the session WebSocket is still open"""
                        try:
                            if hasattr(session, '_ws'):
                                # Check if websocket is closed
                                if hasattr(session._ws, 'close_code') and session._ws.close_code is not None:
                                    return False
                                # Check if websocket is in a closed state
                                if hasattr(session._ws, 'state'):
                                    return session._ws.state.name != 'CLOSED'
                            return True
                        except Exception:
                            return False
                    
                    # NOTE: PyAudio streaming is already started in the immediate task above
                    # We don't need to start it again here - that would create duplicate streams
                    # The immediate task will handle all PyAudio streaming
                    logger.info("ℹ️ PyAudio streaming already started in immediate task above - skipping duplicate start")
                    # Use the immediate task for cleanup
                    # pyaudio_immediate_task is initialized at line 1749 in outer scope and assigned at line 2114
                    # Since Python treats variables assigned anywhere in a function as local, we need to
                    # handle the case where the assignment at line 2114 might not have executed yet
                    try:
                        # Access the variable - it should be in the function's local scope
                        # If the assignment at line 2114 hasn't happened, it will be None (from line 1749)
                        audio_task = pyaudio_immediate_task
                    except UnboundLocalError:
                        # This shouldn't happen since it's initialized at line 1749, but handle it gracefully
                        logger.error("❌ CRITICAL: pyaudio_immediate_task not accessible - this is a scoping bug")
                        audio_task = None
                    if audio_task is not None:
                        logger.info(f"✅ Using PyAudio immediate task: {id(audio_task)}, done={audio_task.done()}")
                    else:
                        logger.warning("⚠️ pyaudio_immediate_task is None or not accessible")
                        logger.warning("⚠️ This can happen if PyAudio initialization was skipped or failed")
                        # Set to None to avoid errors downstream
                        audio_task = None
                    
                    logger.info("✅ Starting message loop...")
                elif audio_input_queue:
                    logger.info(f"🎤 Starting audio processing task from queue, queue_size={audio_input_queue.qsize()}")
                    
                    # Start audio input task (runs in background)
                    audio_task = asyncio.create_task(send_audio_input())
                else:
                    audio_task = None
                    
                # Iterate over tool calls and yield results
                # Run both tasks concurrently - audio sending and message receiving
                if audio_task:
                    try:
                        logger.info(f"🔄 Starting to iterate over handle_tool_calls generator...")
                        message_count = 0
                        async for result in handle_tool_calls():
                            message_count += 1
                            logger.debug(f"📨 Received result #{message_count} from handle_tool_calls: text={bool(result[0]) if result and len(result) > 0 else False}, audio={bool(result[1]) if result and len(result) > 1 else False}")
                            yield result
                        logger.info(f"✅ Finished iterating over handle_tool_calls - processed {message_count} messages")
                        
                        # CRITICAL: In PyAudio mode, if audio_stream_end was sent but no response received, wait longer
                        # Check if audio_stream_end was sent recently (within last 60 seconds)
                        if use_pyaudio_input and message_count == 0 and audio_stream_end_sent_time:
                            time_since_end = asyncio.get_event_loop().time() - audio_stream_end_sent_time
                            if time_since_end < 60.0:
                                logger.warning(f"⚠️ Generator completed but no messages received after audio_stream_end ({time_since_end:.1f}s ago)")
                                logger.info("🔄 Waiting longer for Gemini response...")
                                # Wait up to 60 seconds total for response
                                wait_remaining = 60.0 - time_since_end
                                if wait_remaining > 0:
                                    try:
                                        # Continue waiting for messages in the queue
                                        waited_additional = 0
                                        while waited_additional < wait_remaining:
                                            try:
                                                message = await asyncio.wait_for(message_queue.get(), timeout=min(2.0, wait_remaining - waited_additional))
                                                if message is not None:
                                                    logger.info(f"📨 Found delayed message after {waited_additional:.1f}s additional wait")
                                                    # Process this message - would need to yield it
                                                    # For now, just log it
                                                    logger.info(f"📨 Delayed message type: {type(message).__name__}")
                                                    message_count += 1
                                                    # Break to process message (would need to yield it properly)
                                                    break
                                            except asyncio.TimeoutError:
                                                waited_additional += 2.0
                                                continue
                                    except Exception as wait_err:
                                        logger.warning(f"⚠️ Error waiting for delayed response: {wait_err}")
                        
                        # CRITICAL: In PyAudio mode, keep the session alive even if no messages were processed
                        # The monitor needs to keep running to detect when user stops speaking
                        if use_pyaudio_input and message_count == 0:
                            logger.info("🔄 PyAudio mode: No messages yet, but keeping session alive for user input...")
                            logger.info("🔄 Monitor should still be running - waiting for user to speak...")
                            logger.info("🔄 Session will stay open until user speaks or session is explicitly closed")
                            
                            # Keep the session alive by waiting for either:
                            # 1. A message comes through (user spoke and got response) - handled by receive loop
                            # 2. The monitor detects user stopped speaking and sends audio_stream_end
                            # 3. The session is explicitly closed
                            # Don't exit the session context yet - let the monitor and receive loop do their jobs
                            
                            # Wait for the receive loop to potentially receive messages
                            # The receive loop is running in parallel and will put messages in the queue
                            # We'll check the queue periodically to see if any messages arrived
                            wait_timeout = 300  # Wait up to 5 minutes for user interaction
                            check_interval = 1.0  # Check every second
                            waited = 0
                            
                            try:
                                while waited < wait_timeout:
                                    # CRITICAL: Check if session is closed - if so, stop waiting
                                    if hasattr(session, '_ws'):
                                        close_code = getattr(session._ws, 'close_code', None)
                                        if close_code is not None:
                                            logger.warning(f"⚠️ Session closed (close_code={close_code}) while waiting for input - stopping wait loop")
                                            break
                                    
                                    # Check if there are any messages in the queue
                                    try:
                                        # Try to get a message without blocking
                                        message = message_queue.get_nowait()
                                        if message is not None:
                                            logger.info(f"📨 Found message in queue after waiting {waited}s, processing...")
                                            # Process this message
                                            message_count += 1
                                            # Yield the message result (would need to process it)
                                            # For now, just log it
                                            logger.info(f"📨 Message type: {type(message).__name__}")
                                            break  # Exit wait loop to process message
                                    except asyncio.QueueEmpty:
                                        # No messages yet, continue waiting
                                        pass
                                    
                                    # Wait a bit before checking again
                                    await asyncio.sleep(check_interval)
                                    waited += check_interval
                                    
                                    # Log progress every 10 seconds
                                    if int(waited) % 10 == 0:
                                        logger.info(f"⏳ Still waiting for user input... ({int(waited)}s elapsed)")
                                
                                if waited >= wait_timeout:
                                    logger.info(f"⏰ PyAudio mode: Timeout after {wait_timeout}s, but monitor may still be active")
                            except asyncio.CancelledError:
                                logger.info("🛑 PyAudio mode: Session cancelled while waiting for user input")
                    except Exception as e:
                        error_type = type(e).__name__
                        if "ConnectionClosed" in error_type or "ConnectionClosedOK" in error_type:
                            logger.info(f"🔌 WebSocket connection closed: {e}")
                            # Connection closed normally - this is okay
                        else:
                            logger.error(f"❌ Error in message receiving: {e}", exc_info=True)
                            raise
                    finally:
                        # Cancel keep-alive task when done
                        # Keep-alive task removed - PyAudio streaming is sufficient
                        
                        # Cancel audio task when done
                        if audio_task:
                            # CRITICAL FIX: Only set stop event for final cleanup, not during normal operation
                            # PyAudio should keep streaming during normal operation to keep session alive
                            # Only stop it when the session is actually ending
                            if use_pyaudio_input and pyaudio_stop_event:
                                # Check if session is still open - only stop if session is closing
                                try:
                                    if hasattr(session, '_ws'):
                                        close_code = getattr(session._ws, 'close_code', None)
                                        if close_code is not None:
                                            # Session is closing, safe to stop PyAudio
                                            logger.info(f"🛑 Session closing (close_code={close_code}), stopping PyAudio")
                                            pyaudio_stop_event.set()
                                        else:
                                            # Session still open - keep PyAudio streaming
                                            logger.info("ℹ️ Session still open, keeping PyAudio streaming")
                                except Exception:
                                    # If we can't check, set the event to be safe
                                    pyaudio_stop_event.set()
                            audio_task.cancel()
                            try:
                                await audio_task
                            except asyncio.CancelledError:
                                pass
                        
                        # NOTE: Do NOT cancel speech_monitor_task here - it should keep running
                        # as long as the session is active. It will be cancelled when the session context exits.
                else:
                    logger.warning("⚠️ No audio input source configured")
                
                # Cleanup speech monitor when session context is about to exit
                if 'speech_monitor_task' in locals() and speech_monitor_task:
                    logger.info("🛑 Cancelling speech monitor task as session context is ending")
                    speech_monitor_task.cancel()
                    try:
                        await speech_monitor_task
                    except asyncio.CancelledError:
                        pass
                    except Exception as monitor_err:
                        logger.warning(f"⚠️ Error cancelling speech monitor: {monitor_err}")
        
        except ImportError:
            logger.error("google-genai not installed. Install with: pip install google-genai")
            raise
        except Exception as e:
            logger.error(f"❌ Gemini Live API speech-to-speech error: {e}", exc_info=True)
            logger.error(f"❌ Error type: {type(e).__name__}")
            logger.error(f"❌ Error details: {str(e)}")
            # Re-raise to let the caller handle it
            raise

