from fastapi import FastAPI, HTTPException
from llm.api.settings import settings
from llm.api.schemas import ChatCompletionsRequest, ChatCompletionsResponse, ModelsResponse, ModelInfo
from llm.api.providers.ollama import OllamaProvider
from llm.api.observability import (
    setup_fastapi_instrumentation,
    setup_httpx_instrumentation,
    setup_logging,
    setup_metrics,
    setup_tracing,
)

from llm.api.eval.runner import run_eval_suite
from llm.api.agent.react_agent import run_agent
from pydantic import BaseModel

setup_logging()
setup_tracing()
setup_httpx_instrumentation()

app = FastAPI(title="LLM API + Eval + Agent", version="1.0.0")
setup_fastapi_instrumentation(app)
setup_metrics(app)
provider = OllamaProvider()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/v1/models", response_model=ModelsResponse)
async def models():
    try:
        names = await provider.list_models()
        return ModelsResponse(data=[ModelInfo(id=n) for n in names])
    except Exception as e:
        raise HTTPException(502, f"Ollama error: {e}")

@app.post("/v1/chat/completions", response_model=ChatCompletionsResponse)
async def chat_completions(req: ChatCompletionsRequest):
    model = req.model or settings.default_model
    try:
        content = await provider.chat(
            model=model,
            messages=[m.model_dump() for m in req.messages],
            temperature=req.temperature,
            max_tokens=req.max_tokens,
        )
        return ChatCompletionsResponse(
            model=model,
            content=content,
            usage={"prompt_messages": len(req.messages), "max_tokens": req.max_tokens},
        )
    except Exception as e:
        raise HTTPException(502, f"LLM backend error: {e}")

# --- Eval API ---
class EvalRequest(BaseModel):
    models: list[str] | None = None  # если None -> берём все найденные
    suite: str = "default"           # можно расширять

@app.post("/v1/eval/run")
async def eval_run(req: EvalRequest):
    names = req.models
    if not names:
        names = await provider.list_models()
    results = await run_eval_suite(provider, names)
    return {"results": results}

# --- Agent API ---
class AgentRequest(BaseModel):
    model: str | None = None
    goal: str

@app.post("/v1/agent/run")
async def agent_run(req: AgentRequest):
    model = req.model or settings.default_model
    out = await run_agent(provider, model=model, goal=req.goal)
    return out