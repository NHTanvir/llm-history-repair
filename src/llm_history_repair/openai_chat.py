"""OpenAI Chat Completions: assistant tool_calls and role="tool" messages."""

from typing import Any

from ._core import INTERRUPTED, Issue, ResultPool


def process(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[Issue]]:
    pool = ResultPool()
    owner: dict[int, int] = {}  # tool message index -> index of the message before its run
    previous = -1
    for index, message in enumerate(messages):
        if message.get("role") == "tool":
            pool.add(message.get("tool_call_id", ""), index, message)
            owner[index] = previous
        else:
            previous = index

    out: list[dict[str, Any]] = []
    issues: list[Issue] = []
    answered: set[str] = set()
    for index, message in enumerate(messages):
        if message.get("role") == "tool":
            continue
        out.append(message)
        for call in message.get("tool_calls") or []:
            ref = call.get("id", "")
            found = pool.take(ref, index)
            answered.add(ref)
            if found is None:
                issues.append(Issue("HR201", index, f"tool call {ref!r} has no tool message", ref))
                out.append({"role": "tool", "tool_call_id": ref, "content": INTERRUPTED})
                continue
            if owner[found[0]] != index:
                issues.append(Issue("HR203", found[0], f"tool message for {ref!r} is misplaced", ref))
            out.append(found[1])
    return out, issues + pool.leftovers(answered, "HR202", "HR204")
