"""
Math check: calculations are verified with plain Python, not AI.
Gemini only reads the sentence and copies out the numbers; Python does the arithmetic.
Covers: arithmetic, percentages, loan EMIs.
"""
import ast
import operator
import re

from pipeline import _gemini_json

# Only claims that look like calculations are sent to the extractor (saves API calls).
TRIGGER = re.compile(
    r"\d\s*[+×x*÷]\s*\d|=|\bemi\b|%\s*of\b|percent\s+of|per\s*cent\s+of", re.I
)

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _safe_eval(expr):
    """Evaluate a plain arithmetic expression. Anything else raises ValueError."""

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) \
                and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            left, right = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(right) > 10:
                raise ValueError("exponent too large")
            return _OPS[type(n.op)](left, right)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        raise ValueError("unsupported expression")

    return ev(ast.parse(expr.strip(), mode="eval"))


def _emi(principal, annual_rate_percent, months):
    r = annual_rate_percent / 12 / 100
    if r == 0:
        return principal / months
    growth = (1 + r) ** months
    return principal * r * growth / (growth - 1)


def _extract(claim):
    prompt = f"""Read the CLAIM. If it states the RESULT of a calculation, extract the inputs so
that code can recompute it. Do NOT calculate anything yourself and do not correct the claim:
copy the numbers exactly as stated. Use plain numbers (no commas or currency symbols;
1 lakh = 100000, 1 crore = 10000000). Convert loan tenure in years to months.

Return JSON in exactly one of these shapes:
{{"type": "arithmetic", "expression": "12*5", "stated_result": 60}}
{{"type": "percentage", "percent": 15, "of": 2000, "stated_result": 300}}
{{"type": "emi", "principal": 1000000, "annual_rate_percent": 8, "months": 120, "stated_result": 12133}}
{{"type": "none"}}

Use "none" if the claim is not a calculation (a date, a name, a rate, a limit, a law...).
Use only * / + - and parentheses in expressions.

CLAIM:
{claim}"""
    return _gemini_json(prompt)


def check_math(claim):
    """Return a verdict dict like judge_claim, or None if the claim is not a calculation."""
    if not TRIGGER.search(claim):
        return None

    data = _extract(claim)
    kind = data.get("type")
    try:
        stated = float(data["stated_result"])
        if kind == "arithmetic":
            computed = float(_safe_eval(str(data["expression"])))
            formula = f"{data['expression']}"
        elif kind == "percentage":
            computed = float(data["percent"]) / 100 * float(data["of"])
            formula = f"{data['percent']}% of {data['of']}"
        elif kind == "emi":
            computed = _emi(float(data["principal"]), float(data["annual_rate_percent"]), float(data["months"]))
            formula = (
                f"EMI formula: principal {data['principal']}, "
                f"{data['annual_rate_percent']}% a year, {data['months']} months"
            )
        else:
            return None
    except Exception:
        return None  # could not extract cleanly: fall back to the evidence-based check

    tolerance = max(1.0, 0.005 * abs(computed))
    ok = abs(stated - computed) <= tolerance
    return {
        "verdict": "supported" if ok else "contradicted",
        "reason": "Recalculated with code, not AI.",
        "evidence_quote": f"{formula} = {computed:,.2f}",
        "source_url": "",
        "source_title": "",
        "strength": "strong",
        "correction": None if ok else f"The correct value is {computed:,.2f}.",
    }


if __name__ == "__main__":
    tests = [
        "12 × 5 = 60",
        "12 × 5 = 65",
        "15% of 2000 is 350",
        "The EMI on a loan of Rs 10,00,000 at 8% annual interest for 10 years is Rs 12,133.",
        "The EMI on a loan of Rs 10,00,000 at 8% annual interest for 10 years is Rs 15,000.",
        "India gained independence in 1947.",
    ]
    for t in tests:
        r = check_math(t)
        print(t, "->", "not a calculation" if r is None else (r["verdict"], r["evidence_quote"], r["correction"]))