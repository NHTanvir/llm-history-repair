"""Validate and repair tool-call history before an LLM API rejects it."""

from copy import deepcopy
from typing import Any

from . import anthropic, openai_chat, openai_responses
from ._core import Issue, RepairResult

__version__ = "0.1.0"
__all__ = ["APIS", "Issue", "RepairResult", "repair", "validate"]

APIS = {
    "anthropic": anthropic.process,
    "openai-chat": openai_chat.process,
    "openai-responses": openai_responses.process,
}


def repair(messages: list[dict[str, Any]], api: str) -> RepairResult:
    """Return a repaired copy of ``messages`` and the list of problems found."""
    if api not in APIS:
        raise ValueError(f"unknown api {api!r}, expected one of: {', '.join(APIS)}")
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        raise TypeError("messages must be a list of objects")
    original = deepcopy(messages)
    fixed, issues = APIS[api](deepcopy(messages))
    if not issues:
        return RepairResult(original, [])
    return RepairResult(fixed, sorted(issues, key=lambda issue: issue.index))


def validate(messages: list[dict[str, Any]], api: str) -> list[Issue]:
    """Return the problems that would make the API reject ``messages``."""
    return repair(messages, api).issues
