"""Provider adapters (fast pooled async HTTP + sync SMTP/Telegram). Keep credentials on backend."""
from __future__ import annotations

import asyncio
from email.message import EmailMessage
import json
import logging
import os
import re
import smtplib
import ssl
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .messaging import validate_email

logger = logging.getLogger(__name__)

try:
    import httpx as _httpx_mod
except ImportError:  # pragma: no cover - stdlib fallback
    _httpx_mod = None

_HTTP_CLIENTS: dict[int, object] = {}


class DeliveryError(RuntimeError):
    """Provider did not confirm acceptance, or configuration was invalid."""


def _required(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise DeliveryError(f"Missing configuration: {name}")
    return value


def _get_http_client():
    if _httpx_mod is None:
        return None
    loop_id = id(asyncio.get_running_loop())
    client = _HTTP_CLIENTS.get(loop_id)
    if client is None or getattr(client, "is_closed", False):
        client = _httpx_mod.AsyncClient(
            timeout=_httpx_mod.Timeout(connect=5.0, read=10.0, write=5.0, pool=5.0),
            limits=_httpx_mod.Limits(max_connections=16, max_keepalive_connections=8),
            follow_redirects=False,
        )
        _HTTP_CLIENTS[loop_id] = client
    return client


async def aclose_transports() -> None:
    """Close shared async HTTP connection pools cleanly on app shutdown."""
    loop_id = id(asyncio.get_running_loop())
    client = _HTTP_CLIENTS.pop(loop_id, None)
    if client is not None and not getattr(client, "is_closed", True):
        await client.aclose()


def send_email(message) -> None:
    """Send an email synchronously via SMTP (TLS/STARTTLS)."""
    host = _required("SMTP_HOST")
    username = _required("SMTP_USERNAME")
    password = _required("SMTP_PASSWORD")
    try:
        sender = validate_email(_required("SMTP_FROM"))
        port = int(os.environ.get("SMTP_PORT", "465"))
        mode = os.environ.get("SMTP_TLS", "ssl")
        if mode not in {"ssl", "starttls"} or not 1 <= port <= 65535:
            raise ValueError("Invalid SMTP configuration.")
        mail = EmailMessage()
        mail["From"] = sender
        mail["To"] = message.recipient
        mail["Subject"] = message.subject
        mail.set_content(message.body)
        context = ssl.create_default_context()
        if mode == "ssl":
            connection = smtplib.SMTP_SSL(host, port, timeout=15, context=context)
        else:
            connection = smtplib.SMTP(host, port, timeout=15)
        try:
            if mode == "starttls":
                connection.starttls(context=context)
            connection.login(username, password)
            refused = connection.send_message(mail, from_addr=sender, to_addrs=[message.recipient])
            if refused:
                raise DeliveryError("SMTP provider refused the recipient.")
        finally:
            connection.close()
    except DeliveryError:
        raise
    except (ValueError, OSError, smtplib.SMTPException) as exc:
        logger.warning("SMTP delivery failed (%s: %s)", type(exc).__name__, exc)
        raise DeliveryError("SMTP acceptance could not be confirmed.") from None


async def send_email_async(message) -> None:
    """Fast async email sender: uses Resend HTTP API if RESEND_API_KEY is set, else SMTP."""
    resend_key = os.environ.get("RESEND_API_KEY", "").strip()
    if resend_key:
        sender = validate_email(_required("SMTP_FROM"))
        client = _get_http_client()
        if client is None:
            raise DeliveryError("httpx is required for Resend email delivery.")
        try:
            response = await client.post(
                "https://api.resend.com/emails",
                headers={
                    "Authorization": f"Bearer {resend_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "from": sender,
                    "to": [message.recipient],
                    "subject": message.subject,
                    "text": message.body,
                },
            )
        except Exception as exc:
            logger.warning("Resend email delivery failed (%s)", type(exc).__name__)
            raise DeliveryError("Email API acceptance could not be confirmed.") from None
        if not 200 <= response.status_code < 300:
            logger.warning("Resend email rejected with HTTP %s", response.status_code)
            raise DeliveryError("Email provider rejected the message.")
        return

    await asyncio.to_thread(send_email, message)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _validated_telegram_token() -> str:
    token = _required("TELEGRAM_BOT_TOKEN")
    if not re.fullmatch(r"[0-9]+:[A-Za-z0-9_-]+", token):
        raise DeliveryError("Invalid Telegram bot token format.")
    return token


def send_telegram(message) -> None:
    """Send a Telegram message synchronously via stdlib urllib."""
    token = _validated_telegram_token()
    payload = json.dumps({"chat_id": int(message.recipient), "text": message.body})
    request = Request(
        f"https://api.telegram.org/bot{token}/sendMessage",
        data=payload.encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with build_opener(_NoRedirect()).open(request, timeout=15) as response:
            result = json.load(response)
    except (OSError, ValueError) as exc:
        # Never log the request URL because it contains the bot token.
        logger.warning("Telegram delivery failed (%s)", type(exc).__name__)
        raise DeliveryError("Telegram acceptance could not be confirmed.") from None
    if not isinstance(result, dict) or result.get("ok") is not True:
        raise DeliveryError("Telegram rejected the message.")


async def send_telegram_async(message) -> None:
    """Fast async Telegram sender using a pooled keep-alive httpx client when available."""
    token = _validated_telegram_token()
    client = _get_http_client()
    if client is None:
        await asyncio.to_thread(send_telegram, message)
        return

    try:
        response = await client.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": int(message.recipient), "text": message.body},
        )
        result = response.json()
    except Exception as exc:
        logger.warning("Telegram async delivery failed (%s)", type(exc).__name__)
        raise DeliveryError("Telegram acceptance could not be confirmed.") from None

    if response.status_code != 200 or not isinstance(result, dict) or result.get("ok") is not True:
        raise DeliveryError("Telegram rejected the message.")
