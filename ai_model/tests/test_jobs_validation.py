from fastapi.testclient import TestClient

from ai_model.api.main import app
from ai_model.api.settings import settings


def _client() -> TestClient:
    return TestClient(app)


def test_jobs_requires_api_key():
    client = _client()
    r = client.post("/v1/jobs?language=english", files={"file": ("audio.mp3", b"123", "audio/mpeg")})
    assert r.status_code == 401
    assert r.json()["detail"] == "Invalid API key"


def test_jobs_rejects_empty_filename(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))

    client = _client()
    r = client.post(
        "/v1/jobs?language=english",
        headers={"X-API-Key": settings.api_key},
        # Пытаемся передать пустое имя файла
        files={"file": ("", b"123", "audio/mpeg")},
    )

    assert r.status_code in (400, 422)

    if r.status_code == 400:
        assert r.json()["detail"] == "Empty filename"
    else:
        # FastAPI/Starlette могли не создать UploadFile и упасть на валидации
        body = r.json()
        assert "detail" in body
        assert isinstance(body["detail"], list)



def test_jobs_rejects_empty_file(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))

    client = _client()
    r = client.post(
        "/v1/jobs?language=english",
        headers={"X-API-Key": settings.api_key},
        files={"file": ("audio.mp3", b"", "audio/mpeg")},  # пустые байты
    )
    assert r.status_code == 400
    assert r.json()["detail"] == "Empty file"


def test_jobs_rejects_too_large_file(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))

    # Установим лимит в 1 MB, а отправим чуть больше
    monkeypatch.setattr(settings, "max_upload_mb", 1)

    too_big = b"a" * (1 * 1024 * 1024 + 1)

    client = _client()
    r = client.post(
        "/v1/jobs?language=english",
        headers={"X-API-Key": settings.api_key},
        files={"file": ("audio.mp3", too_big, "audio/mpeg")},
    )
    assert r.status_code == 413
    assert "File too large" in r.json()["detail"]


def test_jobs_missing_file_field_returns_422():
    # FastAPI сам вернёт 422, если обязательное поле file отсутствует
    client = _client()
    r = client.post("/v1/jobs?language=english", headers={"X-API-Key": settings.api_key})
    assert r.status_code == 422
