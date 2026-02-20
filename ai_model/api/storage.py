from pathlib import Path
import uuid
from .settings import settings

def ensure_storage():
    Path(settings.storage_dir).mkdir(parents=True, exist_ok=True)

def save_upload_bytes(filename: str, data: bytes) -> str:
    ensure_storage()
    ext = Path(filename).suffix.lower()
    file_id = str(uuid.uuid4())
    path = Path(settings.storage_dir) / f"{file_id}{ext}"
    path.write_bytes(data)
    return str(path)

def read_bytes(path: str) -> bytes:
    return Path(path).read_bytes()
