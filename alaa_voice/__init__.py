"""Arabic Voice Agent — Voice output (TTS) and confirmed Email/Telegram tools."""
from .messaging import ConfirmationError, Message, Messaging, Preview, validate_email
from .tools import create_messaging_tools, format_arabic_preview
from .transports import (
    DeliveryError,
    aclose_transports,
    send_email,
    send_email_async,
    send_telegram,
    send_telegram_async,
)
from .tts import (
    DEFAULT_WARMUP_PHRASES,
    VOICES,
    aclose_tts,
    clean_text_for_speech,
    clear_audio_cache,
    iter_speech_clauses,
    normalize_egyptian_pronunciation,
    split_into_clauses,
    stream_mp3,
    stream_mp3_from_text_stream,
    stream_mp3_pipelined,
    warmup,
)

__all__ = [
    "ConfirmationError",
    "DEFAULT_WARMUP_PHRASES",
    "DeliveryError",
    "Message",
    "Messaging",
    "Preview",
    "VOICES",
    "aclose_transports",
    "aclose_tts",
    "clean_text_for_speech",
    "clear_audio_cache",
    "create_messaging_tools",
    "format_arabic_preview",
    "iter_speech_clauses",
    "normalize_egyptian_pronunciation",
    "send_email",
    "send_email_async",
    "send_telegram",
    "send_telegram_async",
    "split_into_clauses",
    "stream_mp3",
    "stream_mp3_from_text_stream",
    "stream_mp3_pipelined",
    "validate_email",
    "warmup",
]
