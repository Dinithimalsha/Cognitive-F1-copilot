"""
Phase 24: Model Management API Endpoint

Provides HTTP endpoint for hot-swapping AI models.
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional
import logging

from src.brain.agent_manager import agent_manager

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/ai", tags=["AI Model Management"])


class ModelSwapRequest(BaseModel):
    """Request body for model swap."""
    stage: Optional[int] = None  # None = manual control, 0-3 = AI stage


class ModelSwapResponse(BaseModel):
    """Response for model swap."""
    success: bool
    message: str
    current_stage: Optional[int]
    available_stages: list[int]


@router.post("/load-model", response_model=ModelSwapResponse)
async def load_model(request: ModelSwapRequest):
    """
    Hot-swap the AI model.
    
    **Stages**:
    - `null`: Manual control (keyboard)
    - `0`: Stage 0 (Straight track expert)
    - `1`: Stage 1 (Gentle curve expert)
    - `2`: Stage 2 (Moderate curve expert)  
    - `3`: Stage 3 (Tight curve/circular expert)
    
    **Returns**: Success status and available models
    
    **Example**:
    ```json
    POST /ai/load-model
    {
        "stage": 1
    }
    ```
    """
    stage = request.stage
    
    logger.info(f"🔄 Model swap requested: Stage {stage}")
    
    # Attempt swap
    success = agent_manager.swap_model(stage)
    
    if success:
        message = f"Loaded Stage {stage} model" if stage is not None else "Switched to MANUAL control"
        logger.info(f"✅ {message}")
        
        return ModelSwapResponse(
            success=True,
            message=message,
            current_stage=agent_manager.current_stage,
            available_stages=list(agent_manager.discover_models().keys())
        )
    else:
        error_msg = f"Failed to load Stage {stage} model"
        logger.error(f"❌ {error_msg}")
        
        raise HTTPException(
            status_code=404,
            detail=error_msg
        )


@router.get("/models", response_model=dict)
async def list_models():
    """
    List all available trained models.
    
    **Returns**: Dictionary of stage numbers and model paths
    """
    models = agent_manager.discover_models()
    
    return {
        "available_models": {
            str(stage): str(path) for stage, path in models.items()
        },
        "current_stage": agent_manager.current_stage,
        "mode": "manual" if agent_manager.current_agent is None else "ai"
    }


@router.get("/status", response_model=dict)
async def get_ai_status():
    """
    Get current AI system status.
    
    **Returns**: Current mode, stage, and cached models
    """
    return agent_manager.get_status()


if __name__ == "__main__":
    # Test endpoint logic
    print("\n🧪 Testing Model Swap Endpoint Logic...\n")
    
    # List models
    models = agent_manager.discover_models()
    print(f"✅ Discovered {len(models)} models:")
    for stage in models.keys():
        print(f"   Stage {stage}")
    
    # Test swap
    print(f"\n🔄 Testing swap to Stage 1...")
    success = agent_manager.swap_model(1)
    print(f"   Result: {'✅ Success' if success else '❌ Failed'}")
    
    # Check status
    status = agent_manager.get_status()
    print(f"\n📊 Status: {status}\n")
