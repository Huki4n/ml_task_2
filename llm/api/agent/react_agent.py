from llm.api.agent.tools import calculator, get_time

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
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"ЦЕЛЬ: {goal}"},
    ]

    tool_used = []
    for step in range(max_steps):
        out = await provider.chat(model=model, messages=messages, temperature=0.2, max_tokens=256)
        messages.append({"role": "assistant", "content": out})

        if out.strip().startswith("FINAL:"):
            return {"model": model, "goal": goal, "final": out.strip()[6:].strip(), "tool_used": tool_used}

        if out.strip().startswith("TOOL:"):
            lines = [l.strip() for l in out.splitlines() if l.strip()]
            tool = lines[0].split(":", 1)[1].strip() if ":" in lines[0] else ""
            inp = ""
            for l in lines[1:]:
                if l.upper().startswith("INPUT:"):
                    inp = l.split(":", 1)[1].strip()

            if tool == "calculator":
                res = calculator(inp)
            elif tool == "get_time":
                res = get_time()
            else:
                res = "ERROR: unknown tool"

            tool_used.append(tool)
            messages.append(
                {
                    "role": "user",
                    "content": f"TOOL_RESULT ({tool}): {res}\nТеперь выдай FINAL: и только итоговый ответ.",
                }
            )
            continue

    return {"model": model, "goal": goal, "final": None, "tool_used": tool_used, "error": "max_steps_reached"}