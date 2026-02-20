from pydantic import BaseModel

class JobCreateResponse(BaseModel):
    job_id: str
    status: str

class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    error: str | None = None

class JobResultResponse(BaseModel):
    job_id: str
    text: str
    seconds: float | None = None

class ModelInfo(BaseModel):
    name: str
    description: str

class ModelsResponse(BaseModel):
    stt_models: list[ModelInfo]
