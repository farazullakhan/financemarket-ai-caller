"""Database models using MindsDB"""
from typing import Optional, Dict, Any
from datetime import datetime
from pydantic import BaseModel

class ChatSession(BaseModel):
    session_id: str
    user_id: str
    created_at: datetime
    updated_at: datetime
    language: str = "en"
    message_count: int = 0

class ChatMessage(BaseModel):
    message_id: str
    session_id: str
    role: str  # "user" or "assistant"
    content: str
    timestamp: datetime
    metadata: Optional[Dict[str, Any]] = None
    sources: Optional[list] = None

class Appointment(BaseModel):
    appointment_id: str
    user_id: str
    doctor_id: str
    doctor_name: str
    specialization: str
    appointment_date: str
    status: str
    hospital_branch: str
    consultation_fee: float
    created_at: datetime

class Consent(BaseModel):
    consent_id: str
    user_id: str
    consent_type: str
    granted: bool
    granted_at: Optional[datetime] = None

