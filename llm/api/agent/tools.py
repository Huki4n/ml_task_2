import datetime

def calculator(expr: str) -> str:
    # безопасный калькулятор: только цифры и операции
    allowed = set("0123456789+-*/(). ")
    if any(ch not in allowed for ch in expr):
        return "ERROR: forbidden characters"
    try:
        return str(eval(expr, {"__builtins__": {}}, {}))
    except Exception as e:
        return f"ERROR: {e}"

def get_time() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")