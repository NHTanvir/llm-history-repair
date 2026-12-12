"""Shared types and the call/result matching used by every API."""

from dataclasses import dataclass, field
from typing import Any

INTERRUPTED = "Tool call was interrupted and returned no result."


@dataclass(frozen=True)
class Issue:
    code: str
    index: int
    message: str
    ref: str = ""

    def __str__(self) -> str:
        return f"{self.code} at [{self.index}]: {self.message}"


@dataclass
class RepairResult:
    messages: list[dict[str, Any]]
    issues: list[Issue] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.issues)


class ResultPool:
    """Tool results by call id. Each result can answer one earlier call."""

    def __init__(self) -> None:
        self._items: dict[str, list[tuple[int, dict[str, Any]]]] = {}

    def add(self, ref: str, index: int, item: dict[str, Any]) -> None:
        self._items.setdefault(ref, []).append((index, item))

    def take(self, ref: str, after: int) -> tuple[int, dict[str, Any]] | None:
        for pos, (index, item) in enumerate(self._items.get(ref, [])):
            if index > after:
                del self._items[ref][pos]
                return index, item
        return None

    def leftovers(self, answered: set[str], orphan: str, duplicate: str) -> list[Issue]:
        issues = []
        for ref, items in self._items.items():
            for index, _ in items:
                if ref in answered:
                    issues.append(Issue(duplicate, index, f"duplicate result for {ref!r}", ref))
                else:
                    issues.append(Issue(orphan, index, f"result for unknown call {ref!r}", ref))
        return issues
