from typing import Dict, Any
from app.config import settings

async def handle_emergency(user_id: str, message: str) -> Dict[str, Any]:
    """Handle emergency situations"""
    return {
        "response": f"🚨 EMERGENCY: Please call our emergency hotline immediately: {settings.EMERGENCY_HOTLINE}\n\nFor life-threatening emergencies, dial 108 (India) or go to the nearest emergency room immediately.\n\nI'm also connecting you with our emergency response team...",
        "requires_action": True,
        "action_type": "emergency_escalation",
        "escalated": True
    }

def is_emergency(message: str) -> bool:
    """Detect if message indicates emergency"""
    emergency_keywords = [
        "emergency", "urgent", "critical", "ambulance",
        "chest pain", "heart attack", "stroke", "bleeding",
        "severe pain", "unconscious", "can't breathe"
    ]
    message_lower = message.lower()
    return any(keyword in message_lower for keyword in emergency_keywords)

