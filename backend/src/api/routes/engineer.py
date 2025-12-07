from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional
from src.integration.services.race_engineer import race_engineer

router = APIRouter(prefix="/api/engineer", tags=["engineer"])

class ChatRequest(BaseModel):
    message: str
    timestamp: Optional[float] = None

class ChatResponse(BaseModel):
    reply: str
    audio_url: Optional[str] = None

@router.post("/chat", response_model=ChatResponse)
async def chat_with_engineer(request: ChatRequest):
    """
    Send a message to the Race Engineer and get a strategic response.
    """
    try:
        response = await race_engineer.process_command(request.message)
        return ChatResponse(**response)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
