"""All tunable settings in one place. Values can be overridden from the .env file."""
import os

from dotenv import load_dotenv

load_dotenv()

# --- LLM ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
# Any Groq chat model that supports tool calling and streaming. Check the current list at
# https://console.groq.com/docs/tool-use and compare candidates with benchmark.py.
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "8"))
# For reasoning models (gpt-oss) the hidden reasoning tokens probably count against this limit, so a
# small value can end the answer with an empty reply. Keep it generous; short answers come from the prompt.
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "512"))
# Reasoning settings (only sent to models that support them):
#   "auto" = "low" for openai/gpt-oss-*, nothing for other models; "off" = never send; or an explicit value
#   (gpt-oss: low|medium|high). For other reasoning models check the Groq docs for valid values.
REASONING_EFFORT = os.getenv("REASONING_EFFORT", "auto").strip().lower()
# gpt-oss only. False hides the reasoning text from the stream (the model still thinks). Set true to
# measure reasoning_chars in main.py while diagnosing latency.
INCLUDE_REASONING = os.getenv("INCLUDE_REASONING", "false").strip().lower() == "true"
FAQ_FAST_PATH = os.getenv("FAQ_FAST_PATH", "true").strip().lower() == "true"
LOG_LEVEL = os.getenv("LOG_LEVEL", "WARNING").upper()
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.3"))

# --- Memory ---
MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "8"))  # user + assistant messages

# --- Tools ---
TOOL_TIMEOUT_SECONDS = float(os.getenv("TOOL_TIMEOUT_SECONDS", "10"))
# The recipient must appear in something the customer said (stops the LLM from inventing recipients).
REQUIRE_CUSTOMER_GIVEN_RECIPIENT = os.getenv("REQUIRE_CUSTOMER_GIVEN_RECIPIENT", "true").strip().lower() == "true"
PENDING_ACTION_TTL_SECONDS = 300   # a confirmation request expires after 5 minutes
DUPLICATE_WINDOW_SECONDS = 600     # an identical message is not sent twice within 10 minutes

# --- Speakable chunks (what we hand to TTS) ---
FIRST_CHUNK_MIN_CHARS = 25   # the first chunk may end at a comma once it has this many characters
MAX_CHUNK_CHARS = 140        # force a cut at a space if no punctuation arrives for this long

# --- Benchmark ---
LATENCY_BUDGET_SECONDS = float(os.getenv("LATENCY_BUDGET_SECONDS", "1.0"))
