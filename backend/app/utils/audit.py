import logging
from datetime import datetime
from typing import Optional, Dict, Any
from app.utils.safety import mask_phi

logger = logging.getLogger("audit")

def log_chat_interaction(
    user_id: str,
    session_id: str,
    user_query: str,
    assistant_response: str,
    metadata: Optional[Dict[str, Any]] = None
):
    """Log all chat interactions for audit purposes"""
    # Mask PHI in logs
    masked_query = mask_phi(user_query)
    masked_response = mask_phi(assistant_response)
    
    audit_log = {
        "timestamp": datetime.utcnow().isoformat(),
        "user_id": user_id,
        "session_id": session_id,
        "user_query": masked_query,
        "assistant_response": masked_response,
        "metadata": metadata or {}
    }
    
    logger.info(f"AUDIT: {audit_log}")

def log_safety_violation(
    user_id: str,
    session_id: str,
    violation_type: str,
    details: str
):
    """Log safety violations"""
    logger.warning(f"SAFETY_VIOLATION: user_id={user_id}, session_id={session_id}, type={violation_type}, details={details}")

