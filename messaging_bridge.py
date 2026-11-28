import os

import config
from alaa_voice import Messaging, send_email_async, send_telegram_async


async def mock_email_sender(message):
    print(f"   [MOCK EMAIL] to={message.recipient} subject={message.subject!r} body={message.body!r}")


async def mock_telegram_sender(message):
    print(f"   [MOCK TELEGRAM] to={message.recipient} body={message.body!r}")


def build_tool_functions(email_sender=None, telegram_sender=None):
    live = os.getenv("MESSAGING_LIVE", "").lower() == "true"
    domains = [d for d in os.getenv("ALLOWED_EMAIL_DOMAINS", "").split(",") if d.strip()]
    messaging = Messaging(
        email_sender=email_sender or (send_email_async if live else mock_email_sender),
        telegram_sender=telegram_sender or (send_telegram_async if live else mock_telegram_sender),
        max_sends_per_session=int(os.getenv("MAX_SENDS", "10")),
        allowed_email_domains=domains or None,
    )

    async def send(channel, recipient, body, subject=""):
        try:
            preview = messaging.prepare_draft("voice-agent", channel, recipient, body, subject)
            await messaging.decide("voice-agent", preview.confirmation_id, approved=True)
        except ValueError as error:
            return {"success": False, "message_id": None, "error": str(error)}
        return {"success": True, "message_id": None, "error": None}

    async def send_email(recipient_email, subject, body):
        return await send("email", recipient_email, body, subject)

    async def send_telegram(recipient, message):
        return await send("telegram", recipient, message)

    return {"send_email": send_email, "send_telegram": send_telegram}
