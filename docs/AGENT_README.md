# Arabic Voice Agent - AI Agent Component

The AI agent for the Cellula NLP internship voice customer-service system:

    Customer voice -> STT (Esraa) -> **AI agent (this repo)** -> TTS (Alaa) -> voice reply
                                       FastAPI backend + web UI (Malk) connects everything

The agent takes **customer text + session ID** and returns **speakable text chunks**, tool status and escalation events.

## Files

| File | Responsibility |
|---|---|
| `agent.py` | LangGraph workflow, session memory, tool/confirmation/escalation logic, public API |
| `prompts.py` | System prompt + the fixed Arabic sentences produced by code |
| `tools.py` | Tool JSON schemas, argument validation, **mock** tools, and the integration contract for the real tools |
| `knowledge.py` | **Fictional** demo FAQ (replace with the real company data) |
| `config.py` | Model name, timeouts, history limit, chunking limits (overridable from `.env`) |
| `main.py` | Interactive terminal (real LLM, mock tools) |
| `benchmark.py` | Real latency measurement |
| `tests/` | `test_chunker.py`, `test_agent_mock.py` (deterministic), `test_llm_integration.py` (real LLM) |

`config.py` was added to the suggested structure to keep settings out of the logic.

## Architecture

    START -> clear FAQ question? -> yes: faq_answer -> END          (no LLM call)
                                 -> no:  call_llm -> tool requested? -> yes: run_tools -> END
                                                                      -> no:  END

* `faq_answer` (optional, `FAQ_FAST_PATH`): a conservative keyword matcher in `knowledge.py` answers a few simple, complete FAQ questions (hours, plans, payment, billing date) straight from the knowledge base. It never runs for complaints, change requests, long questions, or while a confirmation is pending; everything else goes to the LLM.

* `call_llm`: ONE streaming LLM request per turn. Text is cut into speakable chunks (sentence end, or the first comma once 25+ characters). Tool-call arguments are collected silently and never reach TTS.
* `run_tools`: runs only if the LLM requested a tool. Validates arguments, asks for confirmation, executes, or builds the escalation event. No second LLM call: the sentences the customer hears about confirmation/success/failure are fixed Arabic templates from `prompts.py`.

Why latency stays low: one LLM call per turn, short prompt, the whole small FAQ inside the (cacheable) static part of the prompt, history capped at 8 messages, output capped at 200 tokens, client and graph created once, streaming with sentence-level chunks, no retries.

### Tools (send_email, send_telegram) and confirmation

1. The LLM collects recipient + content, then calls `send_email` / `send_telegram`. This only **prepares** the message.
2. Code validates the arguments (email/Telegram format, non-empty text). Invalid or missing -> the agent asks for the missing field.
3. The exact message is stored as the session's *pending action* and read back to the customer for confirmation.
4. The customer says yes/no -> the LLM calls `confirm_pending_action`. Code sends the **stored** arguments (not anything the LLM repeats), so recipient and text are bound to what was confirmed. The pending action is cleared before sending, so a repeated "yes" cannot send twice. An identical message already sent in the last 10 minutes is blocked.
5. "Sent" is said only if the tool returns `{"success": True}`. Exceptions, timeouts and any other response are reported as "could not confirm it was sent".

Real tool contract (full details in `tools.py`):

    async def send_email(recipient_email, subject, body) -> {"success": bool, "message_id": str|None, "error": str|None}
    async def send_telegram(recipient, message)          -> same shape

### Human escalation

The LLM calls `escalate_to_human(reason, issue_summary)`. The agent yields

    {"type": "escalation", "session_id": ..., "reason": "customer_requested|insufficient_information|cannot_handle|outside_permissions",
     "summary": ..., "last_customer_message": ..., "recent_history": [...], "status": "requested"}

and tells the customer it will *ask* a representative to contact them. It never claims a transfer happened; the backend decides that.

### Memory and its limits

`VoiceAgent.sessions` is a Python dict: `session_id -> Session(history, pending, sent, lock)`. Sessions are isolated by ID; history keeps the last 8 messages; one turn per session runs at a time. Limitations: lost on restart; not shared between workers (run Uvicorn with **one worker** or move sessions to Redis/DB); no expiry, so memory grows with the number of sessions (call `end_session()` when a call ends).

## Safety rules enforced in code (not only by the LLM)

* A message is sent only if the LLM says `confirm` **and** the customer's own words contain a clear yes and no "no" (`customer_said`). Negative, contradictory, ambiguous or too-long answers never send; ambiguous ones keep the pending action and ask again.
* The recipient must appear in something the customer said (`REQUIRE_CUSTOMER_GIVEN_RECIPIENT`). Spoken forms like "ali at example dot com" are accepted.
* One pending action per session; a new send request (different recipient, text, or channel) replaces it and needs a new confirmation. A cancelled or consumed action cannot be confirmed.
* Before a tool runs, the message is marked "uncertain". It becomes "sent" only on `{"success": True}`. After a timeout/exception/invalid response it stays "uncertain" and the identical message is not re-sent automatically. A clear `{"success": False}` allows a retry.
* API errors (`groq.APIError` incl. mid-stream "failed to parse tool call", `httpx` errors) and empty LLM replies produce a short Egyptian Arabic fallback sentence (`source="fallback"`), execute nothing, and are not stored in memory. No automatic retries.

## Latency notes (Groq)

* `openai/gpt-oss-*` are reasoning models: they think before the first content token, so time-to-first-token varies with the amount of reasoning. Use `REASONING_EFFORT=low` (default for gpt-oss). `main.py` prints `first event` (first reasoning/content/tool token) next to `first token`; turn on `INCLUDE_REASONING=true` to see `reasoning_chars`.
* Non-reasoning candidates to compare: `llama-3.1-8b-instant`, `llama-3.3-70b-versatile` (check your console limits page for what your free tier allows).
* gpt-oss-20b free tier is limited to 8K tokens per minute (Groq rate-limit docs), so repeated tests can hit HTTP 429; use `--pause` in the benchmark.
* Compare models fairly with `python benchmark.py --no-faq --models ...`. Measure Egyptian Arabic quality yourself in `main.py`; benchmarks only measure speed.

## Setup (Windows PowerShell)

    cd voice_agent
    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    Copy-Item .env.example .env        # then put your GROQ_API_KEY inside .env
    chcp 65001                         # UTF-8 so Arabic prints correctly (use Windows Terminal)

If PowerShell blocks the activation script: `Set-ExecutionPolicy -Scope Process Bypass`.

## Run and test

    python main.py                         # interactive, real LLM, mock tools
    python -m pytest                       # deterministic tests (no network)
    python -m pytest -m integration -s     # real LLM tests (needs GROQ_API_KEY)
    python benchmark.py --runs 20          # latency of the agent only

Manual checks in `main.py` (type Arabic): FAQ question; slang ("النت واقع ومش عارف أعمل إيه"); follow-up ("وسرعتها كام؟"); unknown question ("سياسة الاسترجاع إيه؟"); complaint; "ابعت إيميل" with missing details; full email flow then "أيوه" / "لأ"; the same message twice; "عايز أكلم مندوب"; `/new` to confirm sessions are isolated; disconnect Wi-Fi to see the API-failure fallback.

## Connecting the other components

    agent = VoiceAgent(tool_functions={"send_email": alaa_send_email, "send_telegram": alaa_send_telegram})  # create ONCE at startup

    # FastAPI handler (Malk): text comes from Esraa's STT
    async for event in agent.stream_turn(session_id, stt_text):
        if event["type"] == "text_chunk":  await tts_queue.put(event["text"])   # Alaa's TTS speaks each chunk
        elif event["type"] == "escalation": await handle_escalation(event)      # backend performs the handoff
        elif event["type"] == "tool_status": ...                                # optional UI display
        elif event["type"] == "done": ...                                       # event["metrics"] for logging

Non-streaming: `result = await agent.respond(session_id, text)` -> `text, tool_status, escalation, error, metrics`.

## Status

* Implemented: everything above.
* Tested: deterministic tests (see `python -m pytest`) with a fake LLM and mock tools pass (chunking, memory, isolation, history limit, confirmation, cancel, duplicates, validation, failures, escalation, API failure).
* **Not yet tested with the real Groq API**: Egyptian Arabic quality, tool-call behaviour, and all latency numbers. Run `main.py`, the integration tests and `benchmark.py` with your key. No latency result is claimed here.
* Depends on teammates: real tools (Alaa), STT/TTS and the end-to-end 3 s measurement (Esraa, Alaa, Malk), the real knowledge base, and the handoff mechanism in the backend.

Benchmark numbers cover the agent only (time to first LLM token, to the first speakable chunk, total). The 3 s requirement is end-to-end: end of customer speech until audio starts playing.
