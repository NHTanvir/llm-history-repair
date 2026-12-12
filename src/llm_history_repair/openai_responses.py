"""OpenAI Responses API: function_call and function_call_output items."""

from typing import Any

from ._core import INTERRUPTED, Issue, ResultPool

_OUTPUT = "function_call_output"


def _dangling_reasoning(items: list[dict[str, Any]], index: int) -> bool:
    """True when no model output follows the reasoning item."""
    for item in items[index + 1 :]:
        if item.get("type") == "reasoning":
            continue
        return item.get("type") == _OUTPUT or item.get("role") in ("user", "system", "developer")
    return True


def process(items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[Issue]]:
    pool = ResultPool()
    for index, item in enumerate(items):
        if item.get("type") == _OUTPUT:
            pool.add(item.get("call_id", ""), index, item)

    out: list[dict[str, Any]] = []
    issues: list[Issue] = []
    answered: set[str] = set()
    kept: set[int] = set()
    for index, item in enumerate(items):
        kind = item.get("type")
        if kind == _OUTPUT:
            if index in kept:
                out.append(item)
            continue
        if kind == "reasoning" and _dangling_reasoning(items, index):
            ref = item.get("id", "")
            issues.append(Issue("HR303", index, f"reasoning item {ref!r} has no following item", ref))
            continue
        out.append(item)
        if kind != "function_call":
            continue
        ref = item.get("call_id", "")
        found = pool.take(ref, index)
        answered.add(ref)
        if found is None:
            issues.append(Issue("HR301", index, f"function call {ref!r} has no output", ref))
            out.append({"type": _OUTPUT, "call_id": ref, "output": INTERRUPTED})
        else:
            kept.add(found[0])
    return out, issues + pool.leftovers(answered, "HR302", "HR304")
