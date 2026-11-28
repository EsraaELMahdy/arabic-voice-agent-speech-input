"""Validated drafts, per-session safeguards, and a one-time confirmation gate."""
from __future__ import annotations

import asyncio
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import inspect
import re
import secrets
from time import monotonic
from typing import Literal

Channel = Literal["email", "telegram"]
EMAIL = re.compile(
    r"[A-Za-z0-9_+%-]+(?:\.[A-Za-z0-9_+%-]+)*@"
    r"(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,63}",
    re.ASCII,
)


def _text(value, field, limit):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"{field} must contain 1 to {limit} characters.")
    if any(ord(char) < 32 and char not in "\r\n\t" for char in value):
        raise ValueError(f"{field} contains an unsupported control character.")
    try:
        value.encode("utf-8")
    except UnicodeError:
        raise ValueError(f"{field} must be valid Unicode text.") from None
    return value


def validate_email(value):
    if not isinstance(value, str) or len(value) > 254 or not EMAIL.fullmatch(value):
        raise ValueError("Enter one supported email address.")
    if len(value.split("@")[0]) > 64:
        raise ValueError("Email local part exceeds 64 characters.")
    return value


@dataclass(frozen=True)
class Message:
    channel: Channel
    recipient: str
    body: str
    subject: str = ""

    def __post_init__(self):
        if self.channel == "email":
            validate_email(self.recipient)
            _text(self.subject, "Subject", 200)
            if any(char in self.subject for char in "\r\n"):
                raise ValueError("Subject must be a single line.")
            _text(self.body, "Body", 20000)
        elif self.channel == "telegram":
            if (
                not isinstance(self.recipient, str)
                or not re.fullmatch(r"-?[1-9][0-9]{0,15}", self.recipient)
                or abs(int(self.recipient)) >= 2**52
            ):
                raise ValueError("Enter a valid numeric Telegram chat ID.")
            if self.subject != "":
                raise ValueError("Telegram messages have no subject.")
            _text(self.body, "Body", 4096)
            if len(self.body.encode("utf-16-le")) // 2 > 4096:
                raise ValueError("Telegram body exceeds 4096 UTF-16 units.")
        else:
            raise ValueError("Unsupported messaging channel.")


@dataclass(frozen=True)
class Preview:
    confirmation_id: str
    message: Message
    expires_in_seconds: int


class ConfirmationError(ValueError):
    """The draft cannot be approved."""


class Messaging:
    """Use one instance on one backend event loop, per process.

    Supports both sync and async transport senders, per-session rate limiting,
    optional recipient domain allowlisting, and voice-friendly contact aliases.
    """

    def __init__(
        self,
        *,
        email_sender,
        telegram_sender,
        clock=monotonic,
        max_sends_per_session: int = 10,
        allowed_email_domains: Iterable[str] | None = None,
        contacts: Mapping[str, Mapping[str, str]] | None = None,
        default_telegram_chat_id: str | None = None,
    ):
        if max_sends_per_session < 1:
            raise ValueError("max_sends_per_session must be at least 1.")
        self._senders = {"email": email_sender, "telegram": telegram_sender}
        self._clock = clock
        self._pending: dict[str, tuple[Preview, float]] = {}
        self._sent_counts: dict[str, int] = {}
        self._max_sends_per_session = max_sends_per_session
        self._allowed_email_domains = (
            {d.strip().lower() for d in allowed_email_domains if d and d.strip()}
            if allowed_email_domains is not None
            else None
        )
        # contacts format: {"support": {"email": "help@co.com", "telegram": "-100123"}}
        self._contacts = {
            name.strip().lower(): dict(targets)
            for name, targets in (contacts or {}).items()
            if name and name.strip()
        }
        self._default_telegram_chat_id = (
            default_telegram_chat_id.strip() if default_telegram_chat_id else None
        )

    def resolve_recipient(self, channel: Channel, recipient: str | None) -> str:
        """Resolve a voice-friendly contact alias or default Telegram chat ID."""
        raw = (recipient or "").strip()
        if not raw and channel == "telegram" and self._default_telegram_chat_id:
            return self._default_telegram_chat_id
        entry = self._contacts.get(raw.lower())
        if entry and channel in entry:
            return entry[channel]
        return raw

    def _check_policy(self, session_id: str, message: Message) -> None:
        if self._sent_counts.get(session_id, 0) >= self._max_sends_per_session:
            raise ConfirmationError("Session message limit reached.")
        if message.channel == "email" and self._allowed_email_domains is not None:
            domain = message.recipient.rsplit("@", 1)[1].lower()
            if domain not in self._allowed_email_domains:
                raise ValueError("Recipient email domain is not in the allowed list.")

    def prepare(self, session_id: str, message: Message) -> Preview:
        if type(message) is not Message:
            raise TypeError("Provide a validated Message.")
        _text(session_id, "Session ID", 256)
        self._check_policy(session_id, message)
        now = self._clock()
        for owner, (_, expires_at) in list(self._pending.items()):
            if expires_at <= now:
                del self._pending[owner]
        if session_id not in self._pending and len(self._pending) >= 1000:
            raise ConfirmationError("Too many pending drafts. Try again shortly.")
        preview = Preview(secrets.token_urlsafe(24), message, 120)
        self._pending[session_id] = (preview, now + preview.expires_in_seconds)
        return preview

    def prepare_draft(
        self,
        session_id: str,
        channel: Channel,
        recipient: str | None,
        body: str,
        subject: str = "",
    ) -> Preview:
        """Resolve optional voice alias/default target, validate, and create a preview."""
        resolved = self.resolve_recipient(channel, recipient)
        return self.prepare(session_id, Message(channel, resolved, body, subject))

    def get_pending(self, session_id: str) -> Preview | None:
        """Return the active unexpired preview for a session, or None."""
        pending = self._pending.get(session_id)
        if pending is None:
            return None
        preview, expires_at = pending
        if self._clock() >= expires_at:
            self._pending.pop(session_id, None)
            return None
        return preview

    async def decide(self, session_id: str, confirmation_id: str, *, approved: bool):
        """Return 'cancelled' or 'accepted'. Transport errors propagate."""
        if type(approved) is not bool:
            raise ConfirmationError("An explicit boolean decision is required.")
        if not isinstance(session_id, str) or not isinstance(confirmation_id, str):
            raise ConfirmationError("Invalid confirmation identifiers.")
        pending = self._pending.get(session_id)
        if pending is None or pending[0].confirmation_id != confirmation_id:
            raise ConfirmationError("No matching draft for this session.")
        preview, expires_at = self._pending.pop(session_id)
        if self._clock() >= expires_at:
            raise ConfirmationError("Draft expired. Create a new preview.")
        if not approved:
            return "cancelled"
        if self._sent_counts.get(session_id, 0) >= self._max_sends_per_session:
            raise ConfirmationError("Session message limit reached.")
        # Consume before yielding control so concurrent decisions cannot replay it.
        self._sent_counts[session_id] = self._sent_counts.get(session_id, 0) + 1
        sender = self._senders[preview.message.channel]
        if inspect.iscoroutinefunction(sender):
            await sender(preview.message)
        else:
            result = await asyncio.to_thread(sender, preview.message)
            if inspect.isawaitable(result):
                await result
        return "accepted"
