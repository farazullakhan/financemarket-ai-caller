from typing import Dict, Any
from app.services.gemini_service import GeminiService

gemini_service = None

async def handle_lab_request(user_id: str, message: str) -> Dict[str, Any]:
    """Handle lab test requests via RAG"""
    global gemini_service
    if not gemini_service:
        gemini_service = GeminiService()
    
    request_lower = message.lower()
    
    if "download" in request_lower or "report" in request_lower:
        return {
            "response": "To download your lab report, please provide:\n1. Lab test ID or patient ID\n2. Test date",
            "requires_action": True,
            "action_type": "lab_report_download"
        }
    else:
        # Use RAG
        result = gemini_service.generate_response(
            user_query=message,
            use_rag=True,
            category="lab_tests"
        )
        return {
            "response": result["response"],
            "requires_action": False,
            "sources": result["sources"]
        }
