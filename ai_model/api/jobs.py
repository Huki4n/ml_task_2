import uuid
import time
from dataclasses import dataclass
from typing import Dict, Optional

@dataclass
class Job:
    job_id: str
    status: str  # queued/running/done/error
    file_path: str
    language: str | None
    text: str | None = None
    seconds: float | None = None
    error: str | None = None
    created_at: float = time.time()

_JOBS: Dict[str, Job] = {}

def create_job(file_path: str, language: str | None) -> Job:
    job_id = str(uuid.uuid4())
    job = Job(job_id=job_id, status="queued", file_path=file_path, language=language)
    _JOBS[job_id] = job
    return job

def get_job(job_id: str) -> Optional[Job]:
    return _JOBS.get(job_id)

def set_running(job_id: str):
    _JOBS[job_id].status = "running"

def set_done(job_id: str, text: str, seconds: float):
    j = _JOBS[job_id]
    j.status = "done"
    j.text = text
    j.seconds = seconds

def set_error(job_id: str, error: str):
    j = _JOBS[job_id]
    j.status = "error"
    j.error = error
