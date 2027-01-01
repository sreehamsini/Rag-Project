from typing import List, Iterator, Any
from ..utils.logger import logger

class FallbackManager:
    def __init__(self, clients: List[Any]):
        self.clients = clients

    def stream_generate(self, prompt: str, **kwargs) -> Iterator[str]:
        last_error = None
        for client in self.clients:
            try:
                for chunk in client.stream_generate(prompt, **kwargs):
                    yield chunk
                return
            except Exception as e:
                last_error = e
                logger.warning(f"Client {client} failed: {e}. Trying next...")
        yield f"Error: All LLM clients failed ({last_error})." if last_error else "Error: All LLM clients failed."

    def generate(self, prompt: str, **kwargs) -> str:
        last_error = None
        for client in self.clients:
            try:
                return client.generate(prompt, **kwargs)
            except Exception as e:
                last_error = e
                logger.warning(f"Client {client} failed: {e}. Trying next...")
        return f"Error: All LLM clients failed ({last_error})." if last_error else "Error: All LLM clients failed."
