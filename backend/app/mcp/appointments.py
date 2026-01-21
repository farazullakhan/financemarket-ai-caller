from typing import Dict, Any
from app.services.gemini_service import GeminiService

gemini_service = None

async def handle_appointment_request(user_id: str, message: str) -> Dict[str, Any]:
    """Handle appointment-related requests via RAG"""
    global gemini_service
    if not gemini_service:
        gemini_service = GeminiService()
    
    request_lower = message.lower()
    
    if "book" in request_lower or "schedule" in request_lower:
        return {
            "response": "To book an appointment, I'll need a few details:\n1. Doctor specialization\n2. Preferred date and time\n3. Hospital branch",
            "requires_action": True,
            "action_type": "appointment_booking",
            "sources": []
        }
    else:
        # Use RAG for general info
        result = gemini_service.generate_response(
            user_query=message,
            use_rag=True,
            category="doctors"
        )
        return {
            "response": result["response"],
            "requires_action": False,
            "sources": result["sources"]
        }
