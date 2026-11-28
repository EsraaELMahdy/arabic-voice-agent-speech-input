"""Fake Groq client so deterministic tests never touch the network or the real LLM."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import VoiceAgent  # noqa: E402


def _chunk(content=None, tool_call=None, finish_reason=None):
    delta = SimpleNamespace(content=content, tool_calls=[tool_call] if tool_call else None, reasoning=None)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)])


def empty_reply(finish_reason="length"):
    """An LLM answer with no text and no tool call (e.g. all tokens used for reasoning)."""
    return [_chunk(finish_reason=finish_reason)]


def raw_tool_reply(name, raw_arguments):
    """A tool call whose argument string is sent exactly as given (may be invalid JSON)."""
    fn = SimpleNamespace(name=name, arguments=raw_arguments)
    return [_chunk(tool_call=SimpleNamespace(index=0, function=fn))]


def text_reply(*pieces):
    """A scripted LLM answer that streams the given text pieces."""
    return [_chunk(content=p) for p in pieces]


def tool_reply(name, args):
    """A scripted tool call whose JSON arguments arrive in 3 fragments, like the real API."""
    raw = json.dumps(args, ensure_ascii=False)
    third = max(1, len(raw) // 3)
    parts = [raw[:third], raw[third:2 * third], raw[2 * third:]]
    chunks = []
    for i, part in enumerate(parts):
        fn = SimpleNamespace(name=name if i == 0 else None, arguments=part)
        chunks.append(_chunk(tool_call=SimpleNamespace(index=0, function=fn)))
    return chunks


class FakeClient:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []  # keeps every request so tests can inspect the messages sent
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        self.calls.append(kwargs)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item

        async def stream():
            for chunk in item:
                if isinstance(chunk, Exception):  # lets a test fail in the MIDDLE of the stream
                    raise chunk
                yield chunk
        return stream()


@pytest.fixture
def make_agent():
    def _make(script):
        tools = {"send_email": AsyncMock(return_value={"success": True, "message_id": "e1", "error": None}),
                 "send_telegram": AsyncMock(return_value={"success": True, "message_id": "t1", "error": None})}
        client = FakeClient(script)
        return VoiceAgent(client=client, tool_functions=tools), client, tools
    return _make
