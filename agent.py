"""Voice customer-service agent: a minimal LangGraph workflow with (at most) one LLM call per turn.

Public interface (used by FastAPI later):
    agent = VoiceAgent()
    async for event in agent.stream_turn(session_id, text): ...   # streaming, for the voice pipeline
    result = await agent.respond(session_id, text)                # non-streaming, for tests/CLI
Both use the same graph. respond() simply collects the events of stream_turn().

Graph:
    START -> clear FAQ question? -> yes: faq_answer -> END           (no LLM call)
                                 -> no:  call_llm -> tool requested? -> yes: run_tools -> END
                                                                      -> no:  END
"""
import asyncio
import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import AsyncIterator, TypedDict

import groq
import httpx
from groq import AsyncGroq
from langgraph.graph import END, START, StateGraph
from langgraph.types import StreamWriter

import config
import prompts
import tools
from knowledge import find_faq_answer, format_knowledge, normalize_arabic

logger = logging.getLogger("voice_agent")


# ---------------------------------------------------------------------------
# Speakable chunks: cut the LLM text stream at sentence ends (and at the first comma, so the
# customer hears something sooner). Tokens are never sent to TTS one by one.
# ---------------------------------------------------------------------------
SENTENCE_END = ".!?؟\n"
CLAUSE_END = "،,؛;:"


def _is_inside_token(text: str, i: int) -> bool:
    """True if the punctuation at text[i] belongs to a number/address (2.5, 9:30, a@b.com)."""
    ch = text[i]
    prev = text[i - 1] if i > 0 else ""
    nxt = text[i + 1] if i + 1 < len(text) else ""
    if ch in ".:," and prev.isdigit() and nxt.isdigit():
        return True
    if ch == ".":
        if nxt == "":
            return prev.isdigit()  # "2." may become "2.5": wait for more text
        return not nxt.isspace()   # "a@b.com", "www.site.com"
    return False


def pop_chunks(buffer: str, is_first: bool) -> tuple[list[str], str]:
    """Cut finished speakable chunks off the front of buffer. Returns (chunks, rest)."""
    chunks, start = [], 0
    for i, ch in enumerate(buffer):
        ends_sentence = ch in SENTENCE_END and not _is_inside_token(buffer, i)
        ends_clause = (is_first and ch in CLAUSE_END and not _is_inside_token(buffer, i)
                       and i - start + 1 >= config.FIRST_CHUNK_MIN_CHARS)
        too_long = ch == " " and i - start >= config.MAX_CHUNK_CHARS
        if not (ends_sentence or ends_clause or too_long):
            continue
        piece = buffer[start:i + 1].strip()
        if piece:
            chunks.append(piece)
            is_first = False
        start = i + 1
    return chunks, buffer[start:]


def clean_for_speech(text: str) -> str:
    """Remove Markdown symbols the LLM sometimes adds, because TTS would read or choke on them."""
    return re.sub(r"[*_#`>~]", "", text).strip()


# ---------------------------------------------------------------------------
# Deterministic checks on the customer's own words. The LLM proposes ("confirm"/"cancel", a
# recipient), but code decides: a message is sent only if the customer's text contains an explicit
# "yes" and no "no", and the recipient was really given by the customer.
# ---------------------------------------------------------------------------
_NO_WORDS = {w for raw in ["لا", "لاء", "لأ", "no", "nope", "cancel", "الغي", "الغاء", "الغيها", "الغيه", "بلاش",
                           "مش", "استنى", "وقف", "غلط", "تعديل", "عدل", "غير", "غيرها", "stop"]
             for w in normalize_arabic(raw)}
_YES_WORDS = {w for raw in ["ايوه", "ايوا", "ايوة", "اه", "نعم", "تمام", "ماشي", "اوكي", "اوك", "ok", "okay", "yes",
                            "yeah", "موافق", "اكيد", "طبعا", "يلا", "ابعت", "ابعته", "ابعتها", "اتفضل", "صح", "بالظبط"]
              for w in normalize_arabic(raw)}
_CHANNEL_WORDS = {"send_telegram": {"تليجرام", "تلجرام", "تيليجرام", "telegram"},
                  "send_email": {"ايميل", "email", "جيميل", "gmail", "بريد", "ميل"}}
MAX_CONFIRMATION_WORDS = 6  # a real "yes" is short; long answers may contain a new request


def customer_said(text: str, pending_tool: str) -> str:
    """Return "no", "yes" or "unclear". "no" always wins ("تمام بس لأ" -> no)."""
    words = normalize_arabic(text)
    for word in words:
        # Egyptian negation such as "متبعتش" / "ماتبعتهاش" / "مفيش": starts with م, ends with ش
        if word in _NO_WORDS or (len(word) > 3 and word[0] == "م" and word[-1] == "ش"):
            return "no"
    if not any(word in _YES_WORDS for word in words):
        return "unclear"
    other_channel = {w for tool, group in _CHANNEL_WORDS.items() if tool != pending_tool for w in group}
    if len(words) > MAX_CONFIRMATION_WORDS or "@" in text or other_channel & set(words):
        return "unclear"  # "yes, but send it on Telegram" is a NEW request, not a confirmation
    return "yes"


def _squash(text: str) -> str:
    """Letters and digits only, so "ali at example dot com" and "ali@example.com" compare equal."""
    text = re.sub(r"\b(at|dot)\b|آت|دوت|نقطة|نقطه", "", text.lower())
    return re.sub(r"[\W_]+", "", text)


def recipient_given_by_customer(recipient: str, customer_texts: list[str]) -> bool:
    return _squash(recipient) in _squash(" ".join(customer_texts))


# ---------------------------------------------------------------------------
# Session memory (in-memory dict)
# ---------------------------------------------------------------------------
@dataclass
class Session:
    history: list = field(default_factory=list)   # [{"role": "user"|"assistant", "content": str}]
    pending: dict | None = None                   # message waiting for customer confirmation
    attempts: dict = field(default_factory=dict)  # fingerprint -> {"time", "status": "sent"|"uncertain"}
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)  # one turn at a time per session


def fingerprint(tool_name: str, args: dict) -> str:
    """Identifies an exact message (tool + recipient + content)."""
    raw = json.dumps({"tool": tool_name, "args": args}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


class State(TypedDict, total=False):
    session_id: str
    user_text: str
    assistant_text: str    # everything the customer will hear this turn
    tool_calls: list       # tool calls requested by the LLM
    llm_failed: bool
    source: str            # "llm" | "faq" | "fallback"
    tool_seconds: float


class VoiceAgent:
    def __init__(self, client=None, tool_functions: dict | None = None):
        if client is None:
            if not config.GROQ_API_KEY:
                raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and fill it in.")
            # max_retries=0: a silent retry would double the latency; we prefer to fail fast.
            client = AsyncGroq(api_key=config.GROQ_API_KEY, timeout=config.LLM_TIMEOUT_SECONDS, max_retries=0)
        self.client = client  # created once, reused for every request (keeps the HTTP connection warm)
        self.tool_functions = tool_functions or {
            "send_email": tools.mock_send_email,        # MOCKS: replace with the real tools
            "send_telegram": tools.mock_send_telegram,
        }
        self.sessions: dict[str, Session] = {}
        self.static_prompt = prompts.build_system_prompt(format_knowledge())  # built once
        self.graph = self._build_graph()  # compiled once

    # ------------------------------------------------------------------ graph
    def _build_graph(self):
        graph = StateGraph(State)
        graph.add_node("faq_answer", self._faq_answer)
        graph.add_node("call_llm", self._call_llm)
        graph.add_node("run_tools", self._run_tools)
        graph.add_conditional_edges(START, lambda s: "faq_answer" if self._faq_match(s) else "call_llm",
                                    {"faq_answer": "faq_answer", "call_llm": "call_llm"})
        graph.add_edge("faq_answer", END)
        graph.add_conditional_edges("call_llm", lambda s: "run_tools" if s.get("tool_calls") else "end",
                                    {"run_tools": "run_tools", "end": END})
        graph.add_edge("run_tools", END)
        return graph.compile()

    def _session_note(self, session: Session) -> str:
        """Dynamic part of the system prompt. It goes last so the static part stays cacheable."""
        pending = self._valid_pending(session)
        if pending:
            return f"Pending action awaiting customer confirmation: {pending['tool']} {json.dumps(pending['args'], ensure_ascii=False)}"
        return "Pending action: none"

    @staticmethod
    def _valid_pending(session: Session) -> dict | None:
        pending = session.pending
        if pending and time.monotonic() - pending["created"] <= config.PENDING_ACTION_TTL_SECONDS:
            return pending
        session.pending = None
        return None

    def _faq_match(self, state: State) -> str | None:
        """FAQ fast path: only for a clear, simple question and never while a confirmation is pending."""
        if not config.FAQ_FAST_PATH or self._valid_pending(self.sessions[state["session_id"]]):
            return None
        return find_faq_answer(state["user_text"])

    async def _faq_answer(self, state: State, writer: StreamWriter) -> dict:
        """Node 0 (optional): answer a clear FAQ question straight from the knowledge base, no LLM call."""
        answer = self._faq_match(state)
        chunks, rest = pop_chunks(answer, is_first=True)
        for text in chunks + ([rest.strip()] if rest.strip() else []):
            writer({"type": "text_chunk", "text": text})
        return {"assistant_text": answer, "source": "faq"}

    def _llm_options(self) -> dict:
        """Optional reasoning parameters; sent only when the model supports them."""
        options, model = {}, config.LLM_MODEL
        effort = config.REASONING_EFFORT
        if effort == "auto":
            effort = "low" if "gpt-oss" in model else ""
        if effort and effort != "off":
            options["reasoning_effort"] = effort
        if "gpt-oss" in model and not config.INCLUDE_REASONING:
            options["include_reasoning"] = False
        return options

    async def _call_llm(self, state: State, writer: StreamWriter) -> dict:
        """Node 1: ONE streaming LLM request. Text is cut into speakable chunks as it arrives;
        tool-call arguments are collected silently and never reach TTS."""
        session = self.sessions[state["session_id"]]
        messages = [{"role": "system", "content": self.static_prompt + "\n\n" + self._session_note(session)}]
        messages += session.history
        messages.append({"role": "user", "content": state["user_text"]})

        buffer, spoken, is_first, got_token, got_event = "", [], True, False, False
        reasoning_chars, finish_reason = 0, None
        tool_calls: dict[int, dict] = {}
        try:
            stream = await self.client.chat.completions.create(
                model=config.LLM_MODEL, messages=messages, tools=tools.TOOL_SCHEMAS, tool_choice="auto",
                stream=True, max_completion_tokens=config.MAX_OUTPUT_TOKENS, temperature=config.TEMPERATURE,
                **self._llm_options(),
            )
            async for chunk in stream:
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                finish_reason = choice.finish_reason or finish_reason
                delta = choice.delta
                reasoning = getattr(delta, "reasoning", None)
                if reasoning:
                    reasoning_chars += len(reasoning)
                if (reasoning or delta.content or delta.tool_calls) and not got_event:
                    got_event = True
                    writer({"type": "_first_event"})
                if delta.content:
                    if not got_token:
                        got_token = True
                        writer({"type": "_first_token"})
                    buffer += delta.content
                    chunks, buffer = pop_chunks(buffer, is_first)
                    for text in chunks:
                        is_first = False
                        spoken.append(clean_for_speech(text))
                        writer({"type": "text_chunk", "text": spoken[-1]})
                for call in delta.tool_calls or []:
                    entry = tool_calls.setdefault(call.index, {"name": "", "arguments": ""})
                    if call.function.name:
                        entry["name"] += call.function.name
                    entry["arguments"] += call.function.arguments or ""
        except (groq.APIError, httpx.HTTPError) as error:
            # groq.APIError is the base class: it covers connection errors, timeouts, rate limits, HTTP 400
            # "tool_use_failed", and the plain APIError the SDK raises MID-STREAM when the server fails to
            # parse tool-call arguments. httpx errors can also surface while iterating the stream.
            # Nothing was executed (tools only run after a clean stream), and we never retry automatically.
            logger.error("LLM request failed (%s) after %d spoken chunks: %s", type(error).__name__, len(spoken), error)
            writer({"type": "error", "kind": type(error).__name__})
            fallback = ""
            if not spoken:  # if the customer already heard something, do not add a contradicting sentence
                fallback = prompts.MESSAGES["tool_error" if "tool call" in str(error).lower() else "llm_error"]
                writer({"type": "text_chunk", "text": fallback})
            return {"llm_failed": True, "tool_calls": [], "source": "fallback",
                    "assistant_text": " ".join(spoken) or fallback}
        finally:
            writer({"type": "_diag", "data": {"finish_reason": finish_reason, "reasoning_chars": reasoning_chars}})

        leftover = clean_for_speech(buffer)
        if leftover:
            spoken.append(leftover)
            writer({"type": "text_chunk", "text": leftover})
        if finish_reason == "length":
            logger.warning("LLM stopped because of max_completion_tokens (reasoning_chars=%d)", reasoning_chars)
        if not spoken and not tool_calls:
            # Empty answer (e.g. the token limit was used up by reasoning). Never leave the customer in silence.
            logger.warning("LLM returned an empty reply (finish_reason=%s, reasoning_chars=%d)", finish_reason, reasoning_chars)
            writer({"type": "error", "kind": "EmptyResponse"})
            writer({"type": "text_chunk", "text": prompts.MESSAGES["empty_reply"]})
            return {"llm_failed": True, "tool_calls": [], "source": "fallback",
                    "assistant_text": prompts.MESSAGES["empty_reply"]}
        # Only the first tool call is handled: one action per turn keeps confirmation simple.
        return {"assistant_text": " ".join(spoken), "source": "llm",
                "tool_calls": [tool_calls[i] for i in sorted(tool_calls)][:1]}

    async def _run_tools(self, state: State, writer: StreamWriter) -> dict:
        """Node 2: turn the LLM's tool request into a safe action. Only runs when a tool was requested."""
        session = self.sessions[state["session_id"]]
        call = state["tool_calls"][0]
        try:
            args = json.loads(call["arguments"] or "{}")
        except json.JSONDecodeError:
            logger.error("Invalid tool arguments from LLM for %r: %r", call["name"], call["arguments"])
            args = None

        tool_seconds = 0.0
        if not isinstance(args, dict):
            reply = prompts.MESSAGES["tool_error"]
            writer({"type": "tool_status", "tool": call["name"], "status": "invalid_arguments"})
        elif call["name"] in tools.SEND_FIELDS:
            reply = self._prepare_send(session, call["name"], args, state["user_text"], writer)
        elif call["name"] == "confirm_pending_action":
            reply, tool_seconds = await self._confirm_pending(session, args, state["user_text"], writer)
        elif call["name"] == "escalate_to_human":
            reply = self._escalate(session, state, args, writer)
        else:
            logger.error("LLM called unknown tool %r", call["name"])
            reply = prompts.MESSAGES["tool_error"]
            writer({"type": "tool_status", "tool": call["name"], "status": "unknown_tool"})

        writer({"type": "text_chunk", "text": reply})
        text = (state.get("assistant_text", "") + " " + reply).strip()
        return {"assistant_text": text, "tool_seconds": tool_seconds}

    # ------------------------------------------------------------ tool logic
    def _prepare_send(self, session: Session, tool_name: str, args: dict, user_text: str, writer) -> str:
        """Validate, check the recipient, block duplicates, then store the exact message as the pending
        action (replacing any older one). Nothing is sent here."""
        args = {k: str(args[k]).strip() for k in tools.SEND_FIELDS[tool_name] if k in args}
        bad_fields = tools.validate_send_args(tool_name, args)
        recipient_field = tools.RECIPIENT_FIELD[tool_name]
        if not bad_fields and config.REQUIRE_CUSTOMER_GIVEN_RECIPIENT:
            said_by_customer = [m["content"] for m in session.history if m["role"] == "user"] + [user_text]
            if not recipient_given_by_customer(args[recipient_field], said_by_customer):
                logger.warning("Recipient %r was not given by the customer; ignoring tool call", args[recipient_field])
                bad_fields = [recipient_field]
        if bad_fields:
            writer({"type": "tool_status", "tool": tool_name, "status": "missing_or_invalid_arguments", "fields": bad_fields})
            names = " و".join(dict.fromkeys(prompts.FIELD_NAMES_AR[f] for f in bad_fields))
            return prompts.MESSAGES["need_info"].format(fields=names)

        key = fingerprint(tool_name, args)
        previous = self._recent_attempt(session, key)
        if previous:
            writer({"type": "tool_status", "tool": tool_name, "status": "duplicate_blocked", "previous": previous})
            return prompts.MESSAGES["duplicate_uncertain" if previous == "uncertain" else "duplicate"]

        replaced = self._valid_pending(session) is not None
        session.pending = {"tool": tool_name, "args": args, "fingerprint": key, "created": time.monotonic()}
        writer({"type": "tool_status", "tool": tool_name, "status": "awaiting_confirmation",
                "args": args, "replaced_previous": replaced})
        if tool_name == "send_email":
            return prompts.MESSAGES["confirm_email"].format(
                recipient=args["recipient_email"], subject=args["subject"], body=args["body"])
        return prompts.MESSAGES["confirm_telegram"].format(recipient=args["recipient"], message=args["message"])

    async def _confirm_pending(self, session: Session, args: dict, user_text: str, writer) -> tuple[str, float]:
        """Execute (or drop) the pending message. The arguments come from the stored pending
        action, never from the LLM, so what is sent is exactly what the customer confirmed."""
        pending = self._valid_pending(session)
        if pending is None:
            writer({"type": "tool_status", "tool": "confirm_pending_action", "status": "nothing_pending"})
            return prompts.MESSAGES["nothing_pending"], 0.0

        said = customer_said(user_text, pending["tool"])
        if args.get("decision") == "confirm" and said == "unclear":
            # The LLM thinks it is a confirmation but the customer did not clearly say yes: ask again, keep pending.
            writer({"type": "tool_status", "tool": pending["tool"], "status": "confirmation_unclear"})
            return prompts.MESSAGES["confirm_again"], 0.0

        session.pending = None  # cleared BEFORE sending: a repeated "yes" cannot send twice
        if args.get("decision") != "confirm" or said != "yes":
            writer({"type": "tool_status", "tool": pending["tool"], "status": "cancelled"})
            return prompts.MESSAGES["cancelled"], 0.0

        key = pending["fingerprint"]
        previous = self._recent_attempt(session, key)
        if previous:
            writer({"type": "tool_status", "tool": pending["tool"], "status": "duplicate_blocked", "previous": previous})
            return prompts.MESSAGES["duplicate_uncertain" if previous == "uncertain" else "duplicate"], 0.0

        # Assume the worst until the tool answers: if we are cancelled, time out, or crash, this message
        # stays marked "uncertain" and will not be sent again automatically.
        session.attempts[key] = {"time": time.monotonic(), "status": "uncertain"}
        started = time.perf_counter()
        result = await self._execute_tool(pending["tool"], pending["args"])
        tool_seconds = time.perf_counter() - started
        if result["success"]:
            session.attempts[key]["status"] = "sent"
            writer({"type": "tool_status", "tool": pending["tool"], "status": "sent",
                    "message_id": result.get("message_id"), "tool_seconds": tool_seconds})
            return prompts.MESSAGES["sent_email" if pending["tool"] == "send_email" else "sent_telegram"], tool_seconds
        if not result["uncertain"]:
            del session.attempts[key]  # the tool clearly said "not sent": the customer may retry
        writer({"type": "tool_status", "tool": pending["tool"], "status": "failed",
                "error": result.get("error"), "uncertain": result["uncertain"], "tool_seconds": tool_seconds})
        return prompts.MESSAGES["send_failed"], tool_seconds

    async def _execute_tool(self, tool_name: str, args: dict) -> dict:
        """Call the real (or mock) tool with a timeout. Only {"success": True} counts as sent.
        "uncertain" = we do not know whether the message went out (timeout, exception, bad response)."""
        function = self.tool_functions[tool_name]
        try:
            if asyncio.iscoroutinefunction(function):
                result = await asyncio.wait_for(function(**args), config.TOOL_TIMEOUT_SECONDS)
            else:
                result = await asyncio.wait_for(asyncio.to_thread(function, **args), config.TOOL_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            logger.error("Tool %s timed out", tool_name)
            return {"success": False, "uncertain": True, "error": "timeout"}
        except Exception as error:  # tools are written by someone else: any exception means "unknown"
            logger.exception("Tool %s raised", tool_name)
            return {"success": False, "uncertain": True, "error": str(error)}
        if not isinstance(result, dict) or "success" not in result:
            logger.error("Tool %s returned an invalid response: %r", tool_name, result)
            return {"success": False, "uncertain": True, "error": "invalid tool response"}
        if result["success"] is not True:
            return {"success": False, "uncertain": False, "error": result.get("error")}
        return result

    def _escalate(self, session: Session, state: State, args: dict, writer) -> str:
        reason = args.get("reason")
        event = {
            "type": "escalation",
            "session_id": state["session_id"],
            "reason": reason if reason in tools.ESCALATION_REASONS else "cannot_handle",
            "summary": str(args.get("issue_summary") or state["user_text"]).strip(),
            "last_customer_message": state["user_text"],
            "recent_history": session.history[-6:],
            "status": "requested",  # the BACKEND decides if the handoff really happened
        }
        writer(event)
        return prompts.MESSAGES["escalation"]

    @staticmethod
    def _recent_attempt(session: Session, key: str) -> str | None:
        """"sent" / "uncertain" if this exact message was already attempted recently, else None."""
        attempt = session.attempts.get(key)
        if attempt and time.monotonic() - attempt["time"] < config.DUPLICATE_WINDOW_SECONDS:
            return attempt["status"]
        return None

    # ------------------------------------------------------------ public API
    async def stream_turn(self, session_id: str, user_text: str) -> AsyncIterator[dict]:
        """Run one customer turn and yield events:
        {"type": "text_chunk", "text"}   speak this now (send to TTS)
        {"type": "tool_status", ...}     tool decision / result
        {"type": "escalation", ...}      structured handoff request for the backend
        {"type": "error", "kind"}        LLM/API failure or empty reply (a fallback sentence is spoken too)
        {"type": "done", "text", "source", "metrics"}  always the last event; source = "llm" | "faq" | "fallback"
        """
        session = self.sessions.setdefault(session_id, Session())
        if not user_text.strip():  # empty STT result: no LLM call, nothing to say
            yield {"type": "done", "text": "", "source": "none", "metrics": {}}
            return

        async with session.lock:
            started = time.perf_counter()
            metrics: dict = {}
            final_state: dict = {}
            inputs = {"session_id": session_id, "user_text": user_text.strip()}
            async for mode, payload in self.graph.astream(inputs, stream_mode=["custom", "values"]):
                if mode == "values":
                    final_state = payload
                    continue
                elapsed = time.perf_counter() - started
                kind = payload["type"]
                if kind == "_first_token":
                    metrics.setdefault("first_token_s", elapsed)
                    continue
                if kind == "_first_event":
                    metrics.setdefault("first_event_s", elapsed)  # first reasoning OR content OR tool token
                    continue
                if kind == "_diag":
                    metrics.update(payload["data"])
                    continue
                if kind == "text_chunk":
                    metrics.setdefault("first_chunk_s", elapsed)
                yield payload

            metrics["total_s"] = time.perf_counter() - started
            metrics["tool_s"] = final_state.get("tool_seconds")
            spoken = final_state.get("assistant_text", "")
            if not final_state.get("llm_failed") and spoken:
                session.history += [{"role": "user", "content": user_text.strip()},
                                    {"role": "assistant", "content": spoken}]
                session.history = session.history[-config.MAX_HISTORY_MESSAGES:]
                while session.history and session.history[0]["role"] != "user":
                    session.history.pop(0)
            yield {"type": "done", "text": spoken, "source": final_state.get("source", "llm"), "metrics": metrics}

    async def respond(self, session_id: str, user_text: str) -> dict:
        """Non-streaming wrapper around stream_turn() for tests and the CLI."""
        result = {"text": "", "source": None, "tool_status": [], "escalation": None, "error": None, "metrics": {}}
        async for event in self.stream_turn(session_id, user_text):
            if event["type"] == "tool_status":
                result["tool_status"].append(event)
            elif event["type"] == "escalation":
                result["escalation"] = event
            elif event["type"] == "error":
                result["error"] = event["kind"]
            elif event["type"] == "done":
                result.update(text=event["text"], source=event["source"], metrics=event["metrics"])
        return result

    def end_session(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)
