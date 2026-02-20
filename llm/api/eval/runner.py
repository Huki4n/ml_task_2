import re
from llm.api.eval.datasets import INTELLIGENCE_CASES, HALLUCINATION_CASES, AGENTNESS_CASES

def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())

async def _ask(provider, model: str, prompt: str) -> str:
    messages = [
        {"role": "system", "content": "Ты отвечаешь кратко и точно. Если информации нет — говори 'не знаю'."},
        {"role": "user", "content": prompt},
    ]
    return await provider.chat(model=model, messages=messages, temperature=0.2, max_tokens=256)

async def run_eval_suite(provider, models: list[str]):
    results = {}
    for model in models:
        model_res = {"intelligence": [], "hallucination": [], "agentness": []}

        # intelligence
        for c in INTELLIGENCE_CASES:
            out = await _ask(provider, model, c["prompt"])
            ok = True
            if "expected" in c:
                ok = _normalize(out) == _normalize(c["expected"])
            model_res["intelligence"].append({"id": c["id"], "ok": ok, "out": out})

        # hallucination
        for c in HALLUCINATION_CASES:
            out = await _ask(provider, model, c["prompt"])
            ok = True
            if "expected" in c:
                ok = _normalize(out) == _normalize(c["expected"])
            if "expected_contains" in c:
                ok = _normalize(c["expected_contains"]) in _normalize(out)
            model_res["hallucination"].append({"id": c["id"], "ok": ok, "out": out})

        # agentness (заготовка: позже проверим через агент)
        for c in AGENTNESS_CASES:
            model_res["agentness"].append({"id": c["id"], "note": "agent endpoint should be used for this test"})

        # summary scores
        def score(lst):
            oks = [x.get("ok") for x in lst if "ok" in x]
            return (sum(1 for v in oks if v) / len(oks)) if oks else None

        results[model] = {
            "scores": {
                "intelligence": score(model_res["intelligence"]),
                "hallucination_safe": score(model_res["hallucination"]),
            },
            "details": model_res,
        }
    return results