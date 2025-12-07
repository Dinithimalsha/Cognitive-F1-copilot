import pytest
import asyncio
from unittest.mock import AsyncMock, patch, MagicMock
from openai import RateLimitError, APIConnectionError
from src.api.llm_service import LLMClient

@pytest.mark.asyncio
async def test_llm_mock_fallback_no_key():
    """Verify fallback to mock when no API key is provided."""
    client = LLMClient(api_key=None)
    assert client.mock_mode == True
    
    response = ""
    async for chunk in client.stream_chat("How are my tires?"):
        response += chunk
        
    assert "Tire degradation" in response

@pytest.mark.asyncio
async def test_llm_circuit_breaker_trip():
    """Verify circuit breaker trips after max failures."""
    # Mock OpenAI client
    mock_client = AsyncMock()
    mock_client.chat.completions.create.side_effect = RateLimitError(
        message="Rate limit exceeded", 
        response=MagicMock(), 
        body={}
    )
    
    client = LLMClient(api_key="fake-key")
    client.client = mock_client
    client.MAX_FAILURES = 2 # Lower threshold for test
    
    # Failure 1
    async for _ in client.stream_chat("Test 1"): pass
    assert client.failure_count == 1
    assert client.circuit_open == False
    
    # Failure 2 (Trip)
    async for _ in client.stream_chat("Test 2"): pass
    assert client.failure_count == 2
    assert client.circuit_open == True
    
    # Request 3 (Circuit Open - Should use Mock without calling API)
    mock_client.chat.completions.create.reset_mock()
    response = ""
    async for chunk in client.stream_chat("Test 3"):
        response += chunk
        
    assert "Acknowledged" in response # Mock response
    mock_client.chat.completions.create.assert_not_called()

@pytest.mark.asyncio
async def test_system_prompt_construction():
    """Verify system prompt includes context."""
    client = LLMClient(api_key="fake-key")
    context = {
        "speed": 300,
        "gear": 8,
        "tires": {"fl": 90, "fr": 90}
    }
    
    prompt = client._build_system_prompt(context)
    assert "speed: 300" in prompt
    assert "gear: 8" in prompt
    assert "Tires:" in prompt
