import os
import asyncio
import json
import logging
from typing import AsyncGenerator, Optional
from openai import AsyncOpenAI, APIConnectionError, RateLimitError, APIError

logger = logging.getLogger(__name__)

class LLMClient:
    def __init__(self, api_key: Optional[str] = None, provider: str = "openai"):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.provider = provider
        self.client = AsyncOpenAI(api_key=self.api_key) if self.api_key else None
        
        # Circuit Breaker State
        self.failure_count = 0
        self.circuit_open = False
        self.last_failure_time = 0
        self.CIRCUIT_RESET_TIMEOUT = 60 # seconds
        self.MAX_FAILURES = 3

    @property
    def mock_mode(self):
        return not self.api_key

    async def stream_chat(self, message: str, context: Optional[dict] = None) -> AsyncGenerator[str, None]:
        """
        Stream a chat response from the LLM.
        Uses Circuit Breaker pattern to fallback to mock if API is unstable.
        """
        # Check Circuit Breaker
        import time
        if self.circuit_open:
            if time.time() - self.last_failure_time > self.CIRCUIT_RESET_TIMEOUT:
                logger.info("Circuit Breaker: Resetting (Half-Open)")
                self.circuit_open = False
                self.failure_count = 0
            else:
                logger.warning("Circuit Breaker: Open. Using Mock.")
                async for chunk in self._mock_stream_response(message):
                    yield chunk
                return

        if not self.client:
            async for chunk in self._mock_stream_response(message):
                yield chunk
            return

        try:
            # Construct System Prompt from Context
            system_prompt = self._build_system_prompt(context)
            
            stream = await self.client.chat.completions.create(
                model="gpt-4-turbo-preview",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": message}
                ],
                stream=True,
                max_tokens=150, # Keep it concise
                temperature=0.7
            )
            
            async for chunk in stream:
                if chunk.choices[0].delta.content is not None:
                    yield chunk.choices[0].delta.content
                    
            # Success: Reset failures
            self.failure_count = 0
            
        except (APIConnectionError, RateLimitError, APIError) as e:
            self.failure_count += 1
            logger.error(f"LLM API Error: {str(e)}. Failures: {self.failure_count}")
            
            if self.failure_count >= self.MAX_FAILURES:
                self.circuit_open = True
                self.last_failure_time = time.time()
                logger.critical("Circuit Breaker: TRIPPED. Switching to Mock.")
                
            # Fallback to mock for this request
            async for chunk in self._mock_stream_response(message):
                yield chunk

    def _build_system_prompt(self, context: Optional[dict]) -> str:
        """Constructs a context-aware system prompt."""
        base_prompt = (
            "You are a Formula 1 Race Engineer. Your name is 'Bono'. "
            "You are talking to the driver during a race. "
            "Be concise, professional, and strategic. "
            "Keep responses under 20 words unless asked for detailed strategy. "
            "Use the provided telemetry context to give accurate advice."
        )
        
        if context:
            telemetry_str = "\n".join([f"{k}: {v}" for k, v in context.items() if k in ['speed', 'gear', 'rpm', 'position', 'gap_to_rival', 'lap']])
            tire_str = f"Tires: {context.get('tires', {})}"
            return f"{base_prompt}\n\nCURRENT TELEMETRY:\n{telemetry_str}\n{tire_str}"
            
        return base_prompt

    async def _mock_stream_response(self, message: str) -> AsyncGenerator[str, None]:
        """Generates a mock streaming response for testing."""
        
        # Simple keyword matching for "Race Engineer" persona
        response = "Copy that."
        
        if "tire" in message.lower():
            response = "Tire degradation is nominal. Front left at 92%. Recommend extending current stint by 2 laps."
        elif "pit" in message.lower():
            response = "Box box. Window is open. We are looking at a 2.4s stationary time. Traffic is clear on exit."
        elif "weather" in message.lower():
            response = "No rain expected for the next 20 minutes. Track temp is stable at 34°C."
        elif "strategy" in message.lower():
            response = "Plan A is currently optimal. Gap to Hamilton is 4.5s. Keep pushing."
        else:
            response = f"Acknowledged: {message}. I'm analyzing the telemetry. Stand by."

        # Simulate streaming delay
        words = response.split(" ")
        for word in words:
            yield word + " "
            await asyncio.sleep(0.05) # 50ms per word typing effect

# Singleton instance
llm_client = LLMClient()
