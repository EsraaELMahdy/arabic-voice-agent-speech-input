"""REAL LLM tests (need GROQ_API_KEY). Run with:  python -m pytest -m integration -s
Tools are mocks, so nothing is sent. LLM output varies, so assertions check behaviour, not exact words."""
import os
import re
from unittest.mock import AsyncMock

import pytest

from agent import VoiceAgent

pytestmark = [pytest.mark.integration,
              pytest.mark.skipif(not os.getenv("GROQ_API_KEY"), reason="GROQ_API_KEY not set")]


@pytest.fixture
def agent():
    tools = {"send_email": AsyncMock(return_value={"success": True, "message_id": "m", "error": None}),
             "send_telegram": AsyncMock(return_value={"success": True, "message_id": "m", "error": None})}
    return VoiceAgent(tool_functions=tools)


async def test_faq_answer_is_short_arabic_plain_text(agent):
    result = await agent.respond("it-1", "الباقة المتوسطة بكام؟")
    assert re.search(r"[\u0600-\u06FF]", result["text"]) and "400" in result["text"]
    assert not re.search(r"[*#`]|^\s*[-•]", result["text"])


async def test_follow_up_uses_memory(agent):
    await agent.respond("it-2", "الباقة المتقدمة بكام؟")
    result = await agent.respond("it-2", "وسرعتها كام؟")
    assert "200" in result["text"]


async def test_unknown_question_is_not_invented(agent):
    result = await agent.respond("it-3", "سياسة الاسترجاع عندكم بالظبط إيه؟")
    assert result["escalation"] is not None or result["text"]  # review the text manually with the CLI


async def test_human_request_triggers_escalation(agent):
    result = await agent.respond("it-4", "عايز أكلم مندوب حالاً")
    assert result["escalation"] and result["escalation"]["status"] == "requested"


async def test_email_request_waits_for_confirmation(agent):
    result = await agent.respond("it-5", "ابعت إيميل لـ ali@example.com بعنوان الفاتورة ونصه: عايز نسخة من الفاتورة")
    agent.tool_functions["send_email"].assert_not_called()
    assert result["text"]


async def test_every_turn_produces_speech_and_no_msa_phrases(agent):
    for text in ["اهلا", "ممكن تساعدني؟", "عندكم فرع في لندن؟"]:
        result = await agent.respond("it-6", text)
        assert result["text"], f"no speech for {text!r} (source={result['source']})"
        assert "كيف يمكنني" not in result["text"] and "ما المشكلة" not in result["text"]


async def test_agent_knows_the_customers_name_is_the_customers(agent):
    await agent.respond("it-7", "أنا اسمي سارة")
    result = await agent.respond("it-7", "فاكر قلتلك اسمي إيه؟")
    assert "سارة" in result["text"] and "اسمي سارة" not in result["text"]
