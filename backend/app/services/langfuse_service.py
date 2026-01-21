"""
Langfuse Integration for LLM Observability and Logging
"""
from langfuse import Langfuse
from typing import Optional, Dict, Any
import logging
from app.config import settings

logger = logging.getLogger(__name__)

class LangfuseService:
    """Service for Langfuse LLM observability"""
    
    def __init__(self):
        self.langfuse = None
        if settings.ENABLE_LANGFUSE and settings.LANGFUSE_PUBLIC_KEY and settings.LANGFUSE_SECRET_KEY:
            try:
                self.langfuse = Langfuse(
                    public_key=settings.LANGFUSE_PUBLIC_KEY,
                    secret_key=settings.LANGFUSE_SECRET_KEY,
                    host=settings.LANGFUSE_HOST
                )
                logger.info("Langfuse service initialized")
            except Exception as e:
                logger.warning(f"Langfuse initialization failed: {e}")
        else:
            # OPTIMIZED: Reduce log verbosity - only log if enabled
            pass
    
    def log_llm_call(self, 
                     trace_id: str,
                     user_id: Optional[str] = None,
                     query: Optional[str] = None,
                     response: Optional[str] = None,
                     model: Optional[str] = None,
                     metadata: Optional[Dict[str, Any]] = None) -> None:
        """
        Log LLM call to Langfuse
        
        Args:
            trace_id: Unique trace ID
            user_id: User identifier
            query: User query/input
            response: LLM response
            model: Model used
            metadata: Additional metadata
        """
        if not self.langfuse:
            return
        
        try:
            trace = self.langfuse.trace(
                id=trace_id,
                user_id=user_id,
                metadata=metadata or {}
            )
            
            if query:
                trace.generation(
                    name="chat_completion",
                    model=model or settings.GEMINI_MODEL,
                    input=query,
                    output=response
                )
            
            # Flush to ensure data is sent
            self.langfuse.flush()
            
        except Exception as e:
            logger.error(f"Langfuse logging error: {e}")
    
    def log_trace(self, trace_id: str, **kwargs) -> None:
        """Log a trace with custom data"""
        if not self.langfuse:
            return
        
        try:
            self.langfuse.trace(id=trace_id, **kwargs)
            self.langfuse.flush()
        except Exception as e:
            logger.error(f"Langfuse trace logging error: {e}")

