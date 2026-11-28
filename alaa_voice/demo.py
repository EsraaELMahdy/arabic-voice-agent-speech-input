"""Interactive messaging demo. Uses local stubs unless --live is supplied."""
import argparse
import asyncio
import sys

from .messaging import Message, Messaging
from .transports import DeliveryError, send_email, send_telegram


def mock_sender(message):
    print(f"[MOCK] {message.channel} adapter called.")


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("channel", choices=("email", "telegram"))
    parser.add_argument("--live", action="store_true", help="Use configured provider after approval.")
    args = parser.parse_args()
    tools = Messaging(email_sender=send_email if args.live else mock_sender,
                      telegram_sender=send_telegram if args.live else mock_sender)
    try:
        recipient = input("Email address or Telegram chat ID: ").strip()
        subject = input("Subject: ") if args.channel == "email" else ""
        body = input("Message: ")
        preview = tools.prepare("local-demo", Message(args.channel, recipient, body, subject))
        print(f"Mode: {'LIVE' if args.live else 'MOCK'}")
        print(f"Channel: {preview.message.channel}\nRecipient: {preview.message.recipient!r}")
        if subject:
            print(f"Subject: {preview.message.subject!r}")
        print(f"Message: {preview.message.body!r}")
        approved = input("Type SEND to approve this exact draft: ").strip() == "SEND"
        result = await tools.decide("local-demo", preview.confirmation_id, approved=approved)
    except (ValueError, DeliveryError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print("Mock accepted." if result == "accepted" and not args.live else result.capitalize())
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
