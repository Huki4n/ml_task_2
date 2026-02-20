from .settings import settings
import httpx

timeout = httpx.Timeout(
    connect=30.0,
    read=300.0,
    write=30.0,
    pool=30.0
)

async def call_stt_service(file_name: str, file_bytes: bytes, language: str | None):
    url = f"{settings.stt_service_url}/internal/transcribe"
    params = {"language": language or "", "return_timestamps": "true"}

    async with httpx.AsyncClient(timeout=timeout) as client:
        files = {"file": (file_name, file_bytes)}
        r = await client.post(url, params=params, files=files)
        r.raise_for_status()
        return r.json()
