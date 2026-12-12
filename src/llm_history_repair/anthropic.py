"""Anthropic Messages API: tool_use blocks and tool_result blocks."""

from typing import Any

from ._core import INTERRUPTED, Issue, ResultPool


def _blocks(content: Any) -> list[Any]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    return list(content or [])


def _is(block: Any, kind: str) -> bool:
    return isinstance(block, dict) and block.get("type") == kind


def _turns(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Join consecutive same-role messages, as the API does itself."""
    turns: list[dict[str, Any]] = []
    for index, message in enumerate(messages):
        blocks = _blocks(message.get("content"))
        if turns and turns[-1]["role"] == message.get("role"):
            turns[-1]["blocks"] += blocks
        else:
            turns.append({"role": message.get("role"), "blocks": blocks, "index": index})
    return turns


def process(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[Issue]]:
    turns = _turns(messages)
    issues: list[Issue] = []
    pool = ResultPool()
    for number, turn in enumerate(turns):
        if turn["role"] != "user":
            continue
        seen_other = False
        for block in turn["blocks"]:
            if not _is(block, "tool_result"):
                seen_other = True
                continue
            pool.add(block.get("tool_use_id", ""), number, block)
            if seen_other:
                issues.append(Issue("HR103", turn["index"], "tool_result after other content"))
                seen_other = False

    out: list[dict[str, Any]] = []
    answered: set[str] = set()
    waiting: list[dict[str, Any]] = []
    for number, turn in enumerate(turns):
        if turn["role"] == "user":
            rest = [b for b in turn["blocks"] if not _is(b, "tool_result")]
            if waiting or rest:
                out.append({"role": "user", "content": waiting + rest})
            waiting = []
            continue
        if waiting:
            out.append({"role": "user", "content": waiting})
            waiting = []
        if turn["blocks"]:
            out.append({"role": turn["role"], "content": turn["blocks"]})
        for block in turn["blocks"]:
            if not _is(block, "tool_use"):
                continue
            ref = block.get("id", "")
            found = pool.take(ref, number)
            answered.add(ref)
            if found is None:
                issues.append(Issue("HR101", turn["index"], f"tool_use {ref!r} has no result", ref))
                waiting.append(
                    {"type": "tool_result", "tool_use_id": ref, "content": INTERRUPTED, "is_error": True}
                )
                continue
            if found[0] != number + 1:
                where = turns[found[0]]["index"]
                issues.append(Issue("HR110", where, f"result for {ref!r} is not in the next turn", ref))
            waiting.append(found[1])
    if waiting:
        out.append({"role": "user", "content": waiting})
    return out, issues + pool.leftovers(answered, "HR102", "HR111")
