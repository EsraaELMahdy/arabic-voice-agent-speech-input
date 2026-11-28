"""Tool interfaces for the agent.

INTEGRATION CONTRACT (for the teammate who implements the real tools)
---------------------------------------------------------------------
Each tool is an async function (a normal sync function also works) that takes exactly the
keyword arguments below and RETURNS a dict:

    async def send_email(recipient_email: str, subject: str, body: str) -> dict
    async def send_telegram(recipient: str, message: str) -> dict

    return {"success": True,  "message_id": "<id from the provider>", "error": None}
    return {"success": False, "message_id": None, "error": "<short reason>"}

- The agent says "sent" ONLY when the tool returns {"success": True}.
- Raising an exception, timing out, or returning anything else counts as a failure.
- The agent already asks the customer for confirmation and validates the arguments, but the
  real tools should still apply their own safeguards (allow-lists, rate limits, ...).
- `recipient` for Telegram is "@username" or a numeric chat id.

To connect the real tools:
    agent = VoiceAgent(tool_functions={"send_email": real_send_email, "send_telegram": real_send_telegram})
"""
import asyncio
import re

# JSON schemas shown to the LLM (OpenAI/Groq function-calling format).
TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "send_email",
        "description": "Prepare an email to send for the customer. Needs recipient, subject and body.",
        "parameters": {"type": "object", "properties": {
            "recipient_email": {"type": "string", "description": "Recipient email address"},
            "subject": {"type": "string", "description": "Short subject line"},
            "body": {"type": "string", "description": "Email text in the customer's language"},
        }, "required": ["recipient_email", "subject", "body"]},
    }},
    {"type": "function", "function": {
        "name": "send_telegram",
        "description": "Prepare a Telegram message to send for the customer.",
        "parameters": {"type": "object", "properties": {
            "recipient": {"type": "string", "description": "@username or numeric chat id"},
            "message": {"type": "string", "description": "Message text"},
        }, "required": ["recipient", "message"]},
    }},
    {"type": "function", "function": {
        "name": "confirm_pending_action",
        "description": "Customer answered the confirmation question: confirm sends the pending message, cancel drops it.",
        "parameters": {"type": "object", "properties": {
            "decision": {"type": "string", "enum": ["confirm", "cancel"]},
        }, "required": ["decision"]},
    }},
    {"type": "function", "function": {
        "name": "escalate_to_human",
        "description": "Ask for a human representative to take over this customer.",
        "parameters": {"type": "object", "properties": {
            "reason": {"type": "string", "enum": [
                "customer_requested", "insufficient_information", "cannot_handle", "outside_permissions"]},
            "issue_summary": {"type": "string", "description": "One or two sentences describing the customer's issue"},
        }, "required": ["reason", "issue_summary"]},
    }},
]

SEND_FIELDS = {"send_email": ("recipient_email", "subject", "body"), "send_telegram": ("recipient", "message")}
RECIPIENT_FIELD = {"send_email": "recipient_email", "send_telegram": "recipient"}
ESCALATION_REASONS = ["customer_requested", "insufficient_information", "cannot_handle", "outside_permissions"]

EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
TELEGRAM_PATTERN = re.compile(r"^(@[A-Za-z0-9_]{5,32}|-?\d{5,15})$")
MAX_BODY_CHARS = 2000


def validate_send_args(tool_name: str, args: dict) -> list[str]:
    """Return the names of missing or invalid arguments (empty list = valid)."""
    bad = []
    if tool_name == "send_email":
        if not EMAIL_PATTERN.match(str(args.get("recipient_email", "")).strip()):
            bad.append("recipient_email")
        if not str(args.get("subject", "")).strip():
            bad.append("subject")
        body = str(args.get("body", "")).strip()
        if not body or len(body) > MAX_BODY_CHARS:
            bad.append("body")
    elif tool_name == "send_telegram":
        if not TELEGRAM_PATTERN.match(str(args.get("recipient", "")).strip()):
            bad.append("recipient")
        message = str(args.get("message", "")).strip()
        if not message or len(message) > MAX_BODY_CHARS:
            bad.append("message")
    return bad


# ---------------------------------------------------------------------------
# MOCK TOOLS - FOR LOCAL TESTING ONLY. They send nothing; they only print.
# ---------------------------------------------------------------------------
async def mock_send_email(recipient_email: str, subject: str, body: str) -> dict:
    await asyncio.sleep(0.05)  # pretend network time
    print(f"   [MOCK EMAIL] to={recipient_email} subject={subject!r} body={body!r}")
    return {"success": True, "message_id": "mock-email-1", "error": None}


async def mock_send_telegram(recipient: str, message: str) -> dict:
    await asyncio.sleep(0.05)
    print(f"   [MOCK TELEGRAM] to={recipient} message={message!r}")
    return {"success": True, "message_id": "mock-telegram-1", "error": None}
