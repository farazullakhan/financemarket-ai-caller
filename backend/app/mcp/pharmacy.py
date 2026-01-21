from typing import Dict, Any
from app.services.gemini_service import GeminiService

gemini_service = None

async def handle_pharmacy_request(user_id: str, message: str) -> Dict[str, Any]:
    """Handle pharmacy requests via RAG"""
    global gemini_service
    if not gemini_service:
        gemini_service = GeminiService()
    
    request_lower = message.lower()
    
    if "available" in request_lower or "stock" in request_lower:
        return {
            "response": "To check medicine availability, please provide the medicine name.",
            "requires_action": True,
            "action_type": "medicine_availability_check"
        }
    elif "refill" in request_lower:
        return {
            "response": "To refill your prescription, please provide:\n1. Prescription number\n2. Medicine name",
            "requires_action": True,
            "action_type": "prescription_refill"
        }
    else:
        # Use RAG
        result = gemini_service.generate_response(
            user_query=message,
            use_rag=True,
            category="pharmacy"
        )
        return {
            "response": result["response"],
            "requires_action": False,
            "sources": result["sources"]
        }
