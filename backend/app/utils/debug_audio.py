"""
Debug utilities for audio storage and logging
Stores input and output audio files for debugging speech-to-speech issues
"""
import os
import logging
import json
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any
import base64

logger = logging.getLogger(__name__)

# Debug directory structure
DEBUG_BASE_DIR = Path("debug_audio")
DEBUG_INPUT_RAW_DIR = DEBUG_BASE_DIR / "input_raw"
DEBUG_INPUT_PROCESSED_DIR = DEBUG_BASE_DIR / "input_processed"
DEBUG_OUTPUT_DIR = DEBUG_BASE_DIR / "output"
DEBUG_METADATA_DIR = DEBUG_BASE_DIR / "metadata"

# Create directories if they don't exist
for dir_path in [DEBUG_INPUT_RAW_DIR, DEBUG_INPUT_PROCESSED_DIR, DEBUG_OUTPUT_DIR, DEBUG_METADATA_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

class AudioDebugger:
    """Utility class for storing and logging audio for debugging"""
    
    def __init__(self, session_id: str, enabled: bool = True):
        self.session_id = session_id
        self.enabled = enabled
        self.session_dir = None
        
        if enabled:
            # Create session-specific directory
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.session_dir = DEBUG_BASE_DIR / f"session_{session_id}_{timestamp}"
            self.session_dir.mkdir(parents=True, exist_ok=True)
            
            # Create subdirectories for this session
            (self.session_dir / "input_raw").mkdir(exist_ok=True)
            (self.session_dir / "input_processed").mkdir(exist_ok=True)
            (self.session_dir / "output").mkdir(exist_ok=True)
            (self.session_dir / "metadata").mkdir(exist_ok=True)
            
            logger.info(f"🎯 AudioDebugger initialized for session {session_id} at {self.session_dir}")
    
    def save_input_raw(
        self,
        audio_bytes: bytes,
        chunk_index: int,
        metadata: Optional[Dict[str, Any]] = None,
        format: str = "webm"
    ) -> Optional[Path]:
        """Save raw input audio chunk"""
        if not self.enabled or not self.session_dir:
            return None
        
        try:
            filename = f"input_raw_chunk_{chunk_index:04d}.{format}"
            filepath = self.session_dir / "input_raw" / filename
            filepath.write_bytes(audio_bytes)
            
            # Save metadata
            metadata_file = self.session_dir / "input_raw" / f"input_raw_chunk_{chunk_index:04d}_meta.json"
            metadata_data = {
                "chunk_index": chunk_index,
                "size_bytes": len(audio_bytes),
                "format": format,
                "timestamp": datetime.now().isoformat(),
                "first_bytes_hex": audio_bytes[:20].hex() if len(audio_bytes) >= 20 else "too_short",
                **(metadata or {})
            }
            metadata_file.write_text(json.dumps(metadata_data, indent=2))
            
            logger.debug(f"💾 Saved raw input audio: {filename} ({len(audio_bytes)} bytes)")
            return filepath
        except Exception as e:
            logger.error(f"❌ Error saving raw input audio: {e}", exc_info=True)
            return None
    
    def save_input_processed(
        self,
        audio_bytes: bytes,
        chunk_index: int,
        metadata: Optional[Dict[str, Any]] = None,
        format: str = "pcm"
    ) -> Optional[Path]:
        """Save processed input audio (after conversion)"""
        if not self.enabled or not self.session_dir:
            return None
        
        try:
            filename = f"input_processed_chunk_{chunk_index:04d}.{format}"
            filepath = self.session_dir / "input_processed" / filename
            filepath.write_bytes(audio_bytes)
            
            # Save metadata
            metadata_file = self.session_dir / "input_processed" / f"input_processed_chunk_{chunk_index:04d}_meta.json"
            metadata_data = {
                "chunk_index": chunk_index,
                "size_bytes": len(audio_bytes),
                "format": format,
                "timestamp": datetime.now().isoformat(),
                "first_bytes_hex": audio_bytes[:20].hex() if len(audio_bytes) >= 20 else "too_short",
                **(metadata or {})
            }
            metadata_file.write_text(json.dumps(metadata_data, indent=2))
            
            logger.debug(f"💾 Saved processed input audio: {filename} ({len(audio_bytes)} bytes)")
            return filepath
        except Exception as e:
            logger.error(f"❌ Error saving processed input audio: {e}", exc_info=True)
            return None
    
    def save_output(
        self,
        audio_bytes: bytes,
        chunk_index: int,
        metadata: Optional[Dict[str, Any]] = None,
        format: str = "wav"
    ) -> Optional[Path]:
        """Save output audio chunk"""
        if not self.enabled or not self.session_dir:
            return None
        
        try:
            filename = f"output_chunk_{chunk_index:04d}.{format}"
            filepath = self.session_dir / "output" / filename
            filepath.write_bytes(audio_bytes)
            
            # Save metadata
            metadata_file = self.session_dir / "output" / f"output_chunk_{chunk_index:04d}_meta.json"
            metadata_data = {
                "chunk_index": chunk_index,
                "size_bytes": len(audio_bytes),
                "format": format,
                "timestamp": datetime.now().isoformat(),
                "first_bytes_hex": audio_bytes[:20].hex() if len(audio_bytes) >= 20 else "too_short",
                **(metadata or {})
            }
            metadata_file.write_text(json.dumps(metadata_data, indent=2))
            
            logger.debug(f"💾 Saved output audio: {filename} ({len(audio_bytes)} bytes)")
            return filepath
        except Exception as e:
            logger.error(f"❌ Error saving output audio: {e}", exc_info=True)
            return None
    
    def save_accumulated_buffer(
        self,
        buffer: bytes,
        buffer_index: int,
        metadata: Optional[Dict[str, Any]] = None,
        format: str = "webm"
    ) -> Optional[Path]:
        """Save accumulated audio buffer (before processing)"""
        if not self.enabled or not self.session_dir:
            return None
        
        try:
            filename = f"accumulated_buffer_{buffer_index:04d}.{format}"
            filepath = self.session_dir / "input_raw" / filename
            filepath.write_bytes(buffer)
            
            # Save metadata
            metadata_file = self.session_dir / "input_raw" / f"accumulated_buffer_{buffer_index:04d}_meta.json"
            metadata_data = {
                "buffer_index": buffer_index,
                "size_bytes": len(buffer),
                "format": format,
                "timestamp": datetime.now().isoformat(),
                "first_bytes_hex": buffer[:20].hex() if len(buffer) >= 20 else "too_short",
                **(metadata or {})
            }
            metadata_file.write_text(json.dumps(metadata_data, indent=2))
            
            logger.info(f"💾 Saved accumulated buffer: {filename} ({len(buffer)} bytes)")
            return filepath
        except Exception as e:
            logger.error(f"❌ Error saving accumulated buffer: {e}", exc_info=True)
            return None
    
    def log_event(
        self,
        event_type: str,
        message: str,
        data: Optional[Dict[str, Any]] = None
    ):
        """Log a debug event with metadata"""
        if not self.enabled or not self.session_dir:
            return
        
        try:
            log_file = self.session_dir / "metadata" / "events.jsonl"
            event = {
                "timestamp": datetime.now().isoformat(),
                "type": event_type,
                "message": message,
                "session_id": self.session_id,
                **(data or {})
            }
            
            # Append to JSONL file
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(event) + "\n")
            
            logger.debug(f"📝 Logged event: {event_type} - {message}")
        except Exception as e:
            logger.error(f"❌ Error logging event: {e}", exc_info=True)
    
    def save_queue_state(
        self,
        queue_size: int,
        queue_maxsize: int,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """Save queue state snapshot"""
        if not self.enabled or not self.session_dir:
            return
        
        try:
            state_file = self.session_dir / "metadata" / "queue_states.jsonl"
            state = {
                "timestamp": datetime.now().isoformat(),
                "queue_size": queue_size,
                "queue_maxsize": queue_maxsize,
                "queue_usage_percent": (queue_size / queue_maxsize * 100) if queue_maxsize > 0 else 0,
                **(metadata or {})
            }
            
            with open(state_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(state) + "\n")
        except Exception as e:
            logger.error(f"❌ Error saving queue state: {e}", exc_info=True)
    
    def save_session_summary(
        self,
        summary: Dict[str, Any]
    ):
        """Save session summary"""
        if not self.enabled or not self.session_dir:
            return
        
        try:
            summary_file = self.session_dir / "metadata" / "session_summary.json"
            summary["session_id"] = self.session_id
            summary["end_timestamp"] = datetime.now().isoformat()
            summary_file.write_text(json.dumps(summary, indent=2))
            logger.info(f"💾 Saved session summary: {summary_file}")
        except Exception as e:
            logger.error(f"❌ Error saving session summary: {e}", exc_info=True)






