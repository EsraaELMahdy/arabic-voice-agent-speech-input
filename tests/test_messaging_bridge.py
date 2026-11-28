from conftest import FakeClient, tool_reply

from agent import VoiceAgent
from alaa_voice import DeliveryError
from messaging_bridge import build_tool_functions

EMAIL = {"recipient_email": "ali@example.com", "subject": "الفاتورة", "body": "ابعتلي الفاتورة"}
SEND_EMAIL_TEXT = "ابعت إيميل إلى ali@example.com بعنوان الفاتورة"
CONFIRM = {"decision": "confirm"}


class Recorder:
    def __init__(self, error=None):
        self.sent = []
        self.error = error

    async def __call__(self, message):
        if self.error:
            raise self.error
        self.sent.append(message)


def make(email=None, telegram=None):
    email = email or Recorder()
    telegram = telegram or Recorder()
    tools = build_tool_functions(email, telegram)
    return VoiceAgent(client=FakeClient([]), tool_functions=tools), email, telegram


async def send(agent, text, args, tool="send_email"):
    agent.client.script += [tool_reply(tool, args), tool_reply("confirm_pending_action", CONFIRM)]
    await agent.respond("s1", text)
    return await agent.respond("s1", "أيوه")


async def test_email_is_sent():
    agent, email, _ = make()
    result = await send(agent, SEND_EMAIL_TEXT, EMAIL)
    assert [s["status"] for s in result["tool_status"]] == ["sent"]
    sent = email.sent[0]
    assert (sent.recipient, sent.subject, sent.body) == ("ali@example.com", "الفاتورة", "ابعتلي الفاتورة")


async def test_telegram_is_sent():
    agent, _, telegram = make()
    args = {"recipient": "123456789", "message": "تمام"}
    result = await send(agent, "ابعت تليجرام للرقم 123456789", args, "send_telegram")
    assert [s["status"] for s in result["tool_status"]] == ["sent"]
    assert telegram.sent[0].recipient == "123456789"


async def test_domain_not_allowed_is_not_sent(monkeypatch):
    monkeypatch.setenv("ALLOWED_EMAIL_DOMAINS", "company.com")
    agent, email, _ = make()
    result = await send(agent, SEND_EMAIL_TEXT, EMAIL)
    failed = result["tool_status"][0]
    assert failed["status"] == "failed"
    assert failed["uncertain"] is False
    assert email.sent == []


async def test_send_limit(monkeypatch):
    monkeypatch.setenv("MAX_SENDS", "1")
    agent, email, _ = make()
    first = await send(agent, SEND_EMAIL_TEXT, EMAIL)
    second = await send(agent, "ابعت إيميل إلى ali@example.com رسالة تانية", {**EMAIL, "body": "رسالة تانية"})
    assert first["tool_status"][0]["status"] == "sent"
    assert second["tool_status"][0]["status"] == "failed"
    assert len(email.sent) == 1


async def test_provider_error_is_not_repeated():
    agent, email, _ = make(email=Recorder(DeliveryError("timeout")))
    result = await send(agent, SEND_EMAIL_TEXT, EMAIL)
    failed = result["tool_status"][0]
    assert failed["status"] == "failed"
    assert failed["uncertain"] is True
    agent.client.script.append(tool_reply("send_email", EMAIL))
    again = await agent.respond("s1", SEND_EMAIL_TEXT)
    assert again["tool_status"][0]["status"] == "duplicate_blocked"
