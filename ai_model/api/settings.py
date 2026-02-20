from pydantic import BaseModel
import os

class Settings(BaseModel):
    stt_service_url: str = os.getenv("STT_SERVICE_URL", "http://127.0.0.1:8001")
    api_key: str = os.getenv("API_KEY", "dev-key")
    storage_dir: str = os.getenv("STORAGE_DIR", ".storage")
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "50"))

settings = Settings()
