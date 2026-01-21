from typing import Dict, Any
from app.services.gemini_service import GeminiService

gemini_service = None

async def handle_billing_request(user_id: str, message: str) -> Dict[str, Any]:
    """Handle billing requests via RAG"""
    global gemini_service
    if not gemini_service:
        gemini_service = GeminiService()
    
    # Use RAG for billing info
    result = gemini_service.generate_response(
        user_query=message,
        use_rag=True,
        category="billing"
    )
    return {
        "response": result["response"],
        "requires_action": False,
        "sources": result["sources"]
    }
