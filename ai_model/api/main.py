import time
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi import Depends

from .auth import require_api_key
from .settings import settings
from .storage import save_upload_bytes, read_bytes
from .jobs import create_job, get_job, set_running, set_done, set_error
from .schemas import (
    JobCreateResponse, JobStatusResponse, JobResultResponse,
    ModelsResponse, ModelInfo
)
from .client import call_stt_service

app = FastAPI(title="Transcribe API Gateway", version="1.0.0")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/v1/models", response_model=ModelsResponse, dependencies=[Depends(require_api_key)])
def models():
    return ModelsResponse(
        stt_models=[
            ModelInfo(name="openai/whisper-small", description="Баланс качества и скорости (CPU/GPU)"),
            ModelInfo(name="openai/whisper-base", description="Полегче, чуть хуже качество"),
            ModelInfo(name="openai/whisper-tiny", description="Самый быстрый, качество ниже"),
        ]
    )


@app.post("/v1/jobs", response_model=JobCreateResponse, dependencies=[Depends(require_api_key)])
async def create_transcribe_job(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    language: str | None = "russian",
):
    if not file.filename:
        raise HTTPException(400, "Empty filename")

    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(data) > max_bytes:
        raise HTTPException(413, f"File too large (>{settings.max_upload_mb}MB)")

    file_path = save_upload_bytes(file.filename, data)
    job = create_job(file_path=file_path, language=language)

    # Запускаем обработку в фоне
    background.add_task(_run_job, job.job_id, file.filename)

    return JobCreateResponse(job_id=job.job_id, status=job.status)


@app.get("/v1/jobs/{job_id}", response_model=JobStatusResponse, dependencies=[Depends(require_api_key)])
def job_status(job_id: str):
    job = get_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return JobStatusResponse(job_id=job.job_id, status=job.status, error=job.error)


@app.get("/v1/jobs/{job_id}/result", response_model=JobResultResponse, dependencies=[Depends(require_api_key)])
def job_result(job_id: str):
    job = get_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    if job.status != "done":
        raise HTTPException(409, f"Job is not done (status={job.status})")
    return JobResultResponse(job_id=job.job_id, text=job.text or "", seconds=job.seconds)


@app.post("/v1/transcribe", response_model=JobResultResponse, dependencies=[Depends(require_api_key)])
async def transcribe_sync(file: UploadFile = File(...), language: str | None = "russian"):
    # Синхронный “короткий” путь: без jobs
    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file")

    started = time.perf_counter()
    try:
        resp = await call_stt_service(file.filename, data, language)
        return JobResultResponse(job_id="sync", text=resp["text"], seconds=resp.get("seconds"))
    except Exception as e:
        raise HTTPException(502, f"STT service error: {e}")
    finally:
        _ = time.perf_counter() - started


async def _run_job(job_id: str, filename: str):
    try:
        set_running(job_id)
        job = get_job(job_id)
        audio_bytes = read_bytes(job.file_path)

        resp = await call_stt_service(filename, audio_bytes, job.language)
        set_done(job_id, resp["text"], resp.get("seconds", 0.0))
    except Exception as e:
        set_error(job_id, str(e))
