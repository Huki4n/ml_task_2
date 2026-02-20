from pydantic import BaseModel, Field
from typing import Literal, Optional

Role = Literal["system", "user", "assistant"]

class ChatMessage(BaseModel):
    role: Role
    content: str = Field(min_length=1)

class ChatCompletionsRequest(BaseModel):
    model: Optional[str] = None
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float = 0.2
    max_tokens: int = 512

class ChatCompletionsResponse(BaseModel):
    model: str
    content: str
    usage: dict

class ModelInfo(BaseModel):
    id: str

class ModelsResponse(BaseModel):
    data: list[ModelInfo]