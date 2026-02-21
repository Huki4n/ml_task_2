from llm.api.agent.tools import calculator, get_time
from llm.api.observability import (
    get_tracer,
    inc_agent_tool_use,
    inc_tool_call,
    observe_agent_steps,
    start_span,
)
from llm.api.settings import settings

SYSTEM = """Ты агент, который решает задачу пошагово.
Ты ОБЯЗАН соблюдать формат ответа.

Если нужен инструмент, ответь СТРОГО в 2 строки:
TOOL: <calculator|get_time>
INPUT: <строка>

После того как получишь TOOL_RESULT, ты ОБЯЗАН в следующем сообщении выдать итог:
FINAL: <ответ>

Запрещено:
- писать что-либо кроме указанного формата
- повторять TOOL без необходимости
- задавать вопросы пользователю

Доступные инструменты: calculator, get_time
"""

async def run_agent(provider, model: str, goal: str, max_steps: int = 6):
    tracer = get_tracer("llm.api.agent")
    lf_trace = None
    lf_client = None
    if settings.langfuse_public_key and settings.langfuse_secret_key:
        try:
            from langfuse import Langfuse

            lf_client = Langfuse(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_host,
            )
            lf_trace = lf_client.trace(
                name="agent.run",
                input={"goal": goal, "model": model},
                metadata={"agent_type": "react"},
            )
        except Exception:
            lf_client = None
            lf_trace = None

    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"ЦЕЛЬ: {goal}"},
    ]

    tool_used = []
    with start_span(
        "agent.run",
        tracer=tracer,
        attributes={
            "agent.type": "react",
            "agent.model": model,
            "agent.max_steps": max_steps,
            "agent.goal_len": len(goal),
        },
    ) as run_span:
        for step in range(max_steps):
            with start_span("agent.step", tracer=tracer, attributes={"agent.step_index": step + 1}):
                out = await provider.chat(model=model, messages=messages, temperature=0.2, max_tokens=256)
                messages.append({"role": "assistant", "content": out})

                if lf_trace is not None:
                    lf_trace.generation(
                        name="llm.call",
                        model=model,
                        input={"step": step + 1, "goal": goal},
                        output=out,
                    )

                if out.strip().startswith("FINAL:"):
                    observe_agent_steps(step + 1)
                    if tool_used:
                        inc_agent_tool_use()
                    final = out.strip()[6:].strip()
                    if run_span is not None:
                        run_span.set_attribute("agent.steps", step + 1)
                        run_span.set_attribute("agent.tools_used_count", len(tool_used))
                    if lf_trace is not None:
                        lf_trace.update(output={"final": final, "tool_used": tool_used})
                    if lf_client is not None:
                        lf_client.flush()
                    return {"model": model, "goal": goal, "final": final, "tool_used": tool_used}

                if out.strip().startswith("TOOL:"):
                    lines = [l.strip() for l in out.splitlines() if l.strip()]
                    tool = lines[0].split(":", 1)[1].strip() if ":" in lines[0] else ""
                    inp = ""
                    for l in lines[1:]:
                        if l.upper().startswith("INPUT:"):
                            inp = l.split(":", 1)[1].strip()

                    span_name = f"tool.{tool}" if tool else "tool.unknown"
                    with start_span(span_name, tracer=tracer, attributes={"tool.name": tool}):
                        if tool == "calculator":
                            res = calculator(inp)
                        elif tool == "get_time":
                            res = get_time()
                        else:
                            res = "ERROR: unknown tool"

                    inc_tool_call(tool if tool else "unknown")
                    tool_used.append(tool)
                    messages.append(
                        {
                            "role": "user",
                            "content": f"TOOL_RESULT ({tool}): {res}\nТеперь выдай FINAL: и только итоговый ответ.",
                        }
                    )
                    continue

        observe_agent_steps(max_steps)
        if tool_used:
            inc_agent_tool_use()
        if lf_trace is not None:
            lf_trace.update(output={"final": None, "tool_used": tool_used, "error": "max_steps_reached"})
        if lf_client is not None:
            lf_client.flush()
        return {"model": model, "goal": goal, "final": None, "tool_used": tool_used, "error": "max_steps_reached"}