import logging
from typing import Dict, Any, Optional
from src.api.llm_service import llm_client

logger = logging.getLogger(__name__)

class RaceEngineerService:
    """
    The 'Voice' of the pit wall.
    Processes natural language commands and generates strategic responses
    based on the current simulation state.
    """

    def __init__(self):
        self.context: Dict[str, Any] = {}

    def update_context(self, telemetry: Dict[str, Any]):
        """Update the current race context from telemetry."""
        self.context = telemetry

    async def process_command(self, text_input: str) -> Dict[str, Any]:
        """
        Process a natural language command from the driver.
        
        Args:
            text_input: The transcribed text from the driver.
            
        Returns:
            Dict containing the 'reply' (text) and optional 'audio_url'.
        """
        logger.info(f"Race Engineer received: {text_input}")
        
        # Construct a prompt with context
        # In a real system, we'd format this nicely for the LLM
        # For now, we pass the raw text and let the mock LLM handle keywords
        # or the real LLM handle the prompt.
        
        # We'll use the stream_chat from LLMClient, but for this API we might want a single response.
        # Let's collect the stream into a single string for the HTTP response.
        
        response_text = ""
        # Pass self.context to stream_chat for system prompt generation
        async for chunk in llm_client.stream_chat(text_input, context=self.context):
            response_text += chunk
            
        logger.info(f"Race Engineer replying: {response_text}")
        
        return {
            "reply": response_text.strip(),
            "audio_url": None # Future: TTS generation
        }

# Global instance
race_engineer = RaceEngineerService()
