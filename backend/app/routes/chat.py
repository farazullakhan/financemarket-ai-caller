from fastapi import APIRouter, HTTPException
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel
from typing import List, Optional, Dict
from app.services.chat_service import ChatService
from app.rag.mindsdb_store import MindsDBVectorStore
import uuid
from datetime import datetime
import base64
import json
import asyncio
import logging

logger = logging.getLogger(__name__)

router = APIRouter()

# Chat service instance
chat_service = ChatService()
db_store = MindsDBVectorStore()

class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None
    user_id: str
    include_audio: bool = True  # Request audio response
    conversation_history: Optional[List[Dict]] = None  # Optional conversation history for context

class ChatResponse(BaseModel):
    response: str
    session_id: str
    sources: Optional[List[str]] = None
    requires_action: bool = False
    action_type: Optional[str] = None
    action_data: Optional[Dict] = None
    language: Optional[str] = None
    audio_base64: Optional[str] = None  # Base64 encoded audio

@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """Main chat endpoint"""
    
    # Create or retrieve session
    if not request.session_id:
        session_id = str(uuid.uuid4())
        try:
            db_store.save_chat_session(session_id, request.user_id)
        except Exception as e:
            pass  # Continue even if DB save fails
    else:
        session_id = request.session_id
    
    # Get conversation history - use from request if provided, otherwise fetch from DB
    conversation_history = request.conversation_history if request.conversation_history else []
    
    # TODO: If not provided in request, fetch from database using session_id
    # if not conversation_history:
    #     try:
    #         conversation_history = db_store.get_conversation_history(session_id, limit=10)
    #     except Exception as e:
    #         logger.debug(f"Could not fetch conversation history: {e}")
    
    # Process message
    try:
        result = chat_service.process_message(
            message=request.message,
            session_id=session_id,
            user_id=request.user_id,
            conversation_history=conversation_history
        )
        
        # Generate audio if requested
        audio_base64 = None
        if request.include_audio:
            try:
                audio_data = chat_service.generate_audio_response(result["response"])
                if audio_data and len(audio_data) > 0:
                    audio_base64 = base64.b64encode(audio_data).decode('utf-8')
                    import logging
                    logger = logging.getLogger(__name__)
                    logger.info(f"Audio encoded successfully - Size: {len(audio_data)} bytes, Base64 length: {len(audio_base64)}")
                else:
                    import logging
                    logger = logging.getLogger(__name__)
                    logger.warning("Audio generation returned empty data")
            except Exception as e:
                import logging
                logger = logging.getLogger(__name__)
                logger.error(f"Error generating/encoding audio: {e}", exc_info=True)
        
        return ChatResponse(
            response=result["response"],
            session_id=session_id,
            sources=result.get("sources", []),
            requires_action=result.get("requires_action", False),
            action_type=result.get("action_type"),
            action_data=result.get("action_data"),
            language=result.get("language", "en"),
            audio_base64=audio_base64
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing chat: {str(e)}")

@router.post("/chat/audio")
async def chat_audio_endpoint(request: ChatRequest):
    """Chat endpoint that returns only audio"""
    if not request.session_id:
        session_id = str(uuid.uuid4())
    else:
        session_id = request.session_id
    
    conversation_history = []
    
    try:
        result = chat_service.process_message(
            message=request.message,
            session_id=session_id,
            user_id=request.user_id,
            conversation_history=conversation_history
        )
        
        # Generate audio
        audio_data = chat_service.generate_audio_response(result["response"])
        
        if audio_data:
            return Response(
                content=audio_data,
                media_type="audio/mpeg",
                headers={
                    "Content-Disposition": f"attachment; filename=response_{session_id}.mp3"
                }
            )
        else:
            raise HTTPException(status_code=500, detail="Audio generation failed")
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing chat: {str(e)}")

@router.get("/sessions/{session_id}")
async def get_session(session_id: str):
    """Get chat session history"""
    # In production, fetch from MindsDB
    return {"session_id": session_id, "status": "Session retrieval from DB - TODO"}

