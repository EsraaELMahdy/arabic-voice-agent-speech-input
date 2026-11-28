"""LangGraph/LangChain-ready draft tools with Arabic confirmation prompts and safeguards.

Security boundary: these tools ONLY create validated previews via Messaging.prepare_draft().
They never expose direct sending or confirmation approval to the LLM.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from typing import Any

from .messaging import ConfirmationError, Messaging, Preview


def format_arabic_preview(preview: Preview) -> str:
    """Build a short, natural Egyptian Arabic voice confirmation prompt for a draft."""
    msg = preview.message
    snippet = msg.body.strip()
    if len(snippet) > 90:
        snippet = snippet[:87].rstrip() + "..."
    if msg.channel == "email":
        return (
            f"جهزت إيميل لـ {msg.recipient} بعنوان {msg.subject}، "
            f"ومحتواه: {snippet}. تحب أبعته ولا ألغيه؟"
        )
    return f"جهزت رسالة تيليجرام، ومحتواها: {snippet}. تحب أبعتها ولا ألغيها؟"


class SimpleAgentTool:
    """Fallback callable tool wrapper when langchain_core is not installed."""

    def __init__(self, *, name: str, description: str, func: Callable[..., dict[str, Any]]):
        self.name = name
        self.description = description
        self._func = func

    def invoke(self, args: dict[str, Any]) -> dict[str, Any]:
        return self._func(**args)

    def __call__(self, **kwargs: Any) -> dict[str, Any]:
        return self._func(**kwargs)


def create_messaging_tools(
    messaging: Messaging,
    session_id_getter: Callable[[], str],
    *,
    prefer_langchain: bool = True,
) -> list[Any]:
    """Create draft_email and draft_telegram_message tools for Mariam's LangGraph agent."""

    def draft_email(recipient: str, subject: str, body: str) -> dict[str, Any]:
        """Prepare a validated email draft for user confirmation (does NOT send yet)."""
        try:
            preview = messaging.prepare_draft(
                session_id_getter(),
                "email",
                recipient,
                body,
                subject,
            )
        except (ValueError, ConfirmationError) as exc:
            return {"status": "error", "error": str(exc)}
        return {
            "status": "pending_confirmation",
            "preview": asdict(preview),
            "arabic_confirmation_prompt": format_arabic_preview(preview),
        }

    def draft_telegram_message(body: str, recipient: str = "") -> dict[str, Any]:
        """Prepare a validated Telegram draft for user confirmation (does NOT send yet)."""
        try:
            preview = messaging.prepare_draft(
                session_id_getter(),
                "telegram",
                recipient,
                body,
            )
        except (ValueError, ConfirmationError) as exc:
            return {"status": "error", "error": str(exc)}
        return {
            "status": "pending_confirmation",
            "preview": asdict(preview),
            "arabic_confirmation_prompt": format_arabic_preview(preview),
        }

    email_desc = (
        "Prepare a validated email draft to send to a customer or contact alias. "
        "Does NOT send immediately; always returns a confirmation prompt to read to the user."
    )
    tg_desc = (
        "Prepare a validated Telegram notification draft. Leave recipient empty to use the "
        "default configured chat ID, or pass a contact alias or numeric chat ID. "
        "Does NOT send immediately; always returns a confirmation prompt to read to the user."
    )

    if prefer_langchain:
        try:
            from langchain_core.tools import StructuredTool

            return [
                StructuredTool.from_function(
                    func=draft_email,
                    name="draft_email",
                    description=email_desc,
                ),
                StructuredTool.from_function(
                    func=draft_telegram_message,
                    name="draft_telegram_message",
                    description=tg_desc,
                ),
            ]
        except ImportError:
            pass

    return [
        SimpleAgentTool(name="draft_email", description=email_desc, func=draft_email),
        SimpleAgentTool(
            name="draft_telegram_message",
            description=tg_desc,
            func=draft_telegram_message,
        ),
    ]
