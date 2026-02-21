from pydantic import BaseModel
import os

class Settings(BaseModel):
    ollama_url: str = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
    default_model: str = os.getenv("DEFAULT_MODEL", "qwen2.5:3b")
    request_timeout_s: float = float(os.getenv("REQUEST_TIMEOUT_S", "1200"))
    service_name: str = os.getenv("SERVICE_NAME", "qwen-api")
    service_version: str = os.getenv("SERVICE_VERSION", "0.1.0")
    env: str = os.getenv("ENV", "local")
    otel_exporter_otlp_traces_endpoint: str = os.getenv(
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
        "http://localhost:4318/v1/traces",
    )
    langfuse_host: str = os.getenv("LANGFUSE_HOST", "http://localhost:3001")
    langfuse_public_key: str = os.getenv("LANGFUSE_PUBLIC_KEY", "")
    langfuse_secret_key: str = os.getenv("LANGFUSE_SECRET_KEY", "")

settings = Settings()