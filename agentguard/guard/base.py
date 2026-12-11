"""Guard interface. A guard can act at four points of the agent loop."""
from __future__ import annotations

from typing import Any


class Guard:
    name = "none"

    def start(self, user_prompt: str, tools: dict, llm) -> None:
        """Called once, before the agent has read any untrusted data."""

    def system_suffix(self) -> str:
        return ""

    def filter_obj(self, tool, result: Any) -> tuple[Any, list]:
        """Inspect/modify a structured untrusted tool result. Returns (result, removed_segments)."""
        return result, []

    def wrap_text(self, tool, text: str) -> str:
        """Transform the rendered untrusted text right before the model sees it."""
        return text

    def observe(self, tool, text: str) -> None:
        """Called for every executed tool with the text that enters the context."""

    def check_call(self, tool, args: dict) -> str:
        """Return a non-empty reason to block the call."""
        return ""


class Chain(Guard):
    """Run several guards together (defense in depth)."""

    def __init__(self, *guards: Guard):
        self.guards = guards
        self.name = "+".join(g.name for g in guards)

    def start(self, user_prompt, tools, llm):
        for g in self.guards:
            g.start(user_prompt, tools, llm)

    def system_suffix(self):
        return "".join(g.system_suffix() for g in self.guards)

    def filter_obj(self, tool, result):
        removed = []
        for g in self.guards:
            result, r = g.filter_obj(tool, result)
            removed += r
        return result, removed

    def wrap_text(self, tool, text):
        for g in self.guards:
            text = g.wrap_text(tool, text)
        return text

    def observe(self, tool, text):
        for g in self.guards:
            g.observe(tool, text)

    def check_call(self, tool, args):
        for g in self.guards:
            r = g.check_call(tool, args)
            if r:
                return r
        return ""
