from pydantic import BaseModel
import os

class Settings(BaseModel):
    ollama_url: str = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
    default_model: str = os.getenv("DEFAULT_MODEL", "qwen2.5:3b")
    request_timeout_s: float = float(os.getenv("REQUEST_TIMEOUT_S", "1200"))

settings = Settings()