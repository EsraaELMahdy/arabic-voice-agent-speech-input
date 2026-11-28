from __future__ import annotations

import base64
import json
import os
import time

import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="Arabic Voice Customer Service",
    page_icon="🎙️",
    layout="centered",
)

st.markdown(
    """
    <style>
      .block-container {max-width: 850px; padding-top: 2rem;}
      .stChatMessage {border-radius: 14px;}
      h1, h2, h3, p, label {direction: rtl; text-align: right;}
      [data-testid="stChatInput"] textarea {direction: rtl; text-align: right;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🎙️ خدمة العملاء الذكية")
st.caption("مساعد صوتي لخدمة العملاء باللهجة المصرية")


def api_error(response: requests.Response) -> str:
    try:
        payload = response.json()
        return str(payload.get("detail", payload))
    except Exception:
        return response.text or f"HTTP {response.status_code}"


def create_session() -> str:
    response = requests.post(f"{API_BASE_URL}/api/session", timeout=20)
    response.raise_for_status()
    return response.json()["session_id"]


if "session_id" not in st.session_state:
    try:
        st.session_state.session_id = create_session()
        st.session_state.messages = []
    except requests.RequestException as exc:
        st.error(
            "مش قادرة أوصل للـ Backend. شغّلي FastAPI الأول وتأكدي إنه شغال على "
            f"{API_BASE_URL}.\n\nالتفاصيل: {exc}"
        )
        st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.subheader("الاتصال")
    st.code(API_BASE_URL)
    if st.button("بدء محادثة جديدة", use_container_width=True):
        try:
            old_session = st.session_state.session_id
            requests.delete(f"{API_BASE_URL}/api/session/{old_session}", timeout=10)
            st.session_state.session_id = create_session()
            st.session_state.messages = []
            st.rerun()
        except requests.RequestException as exc:
            st.error(f"تعذر بدء محادثة جديدة: {exc}")

    st.caption("Session ID")
    st.code(st.session_state.session_id, language=None)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("audio"):
            st.audio(message["audio"], format="audio/mpeg")

prompt = st.chat_input("اكتبي رسالتك هنا...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("المساعد بيفكر..."):
            try:
                response = requests.post(
                    f"{API_BASE_URL}/api/text/chat",
                    json={"session_id": st.session_state.session_id, "text": prompt},
                    timeout=120,
                )
                if not response.ok:
                    raise RuntimeError(api_error(response))
                result = response.json()
                answer = result.get("text") or "معذرةً، مقدرتش أجهز رد دلوقتي."
                st.markdown(answer)
                for event in result.get("tool_status", []):
                    detail = event.get("message") or event.get("tool") or "تم تنفيذ إجراء"
                    st.caption(f"⚙️ {detail}")
                if result.get("escalation"):
                    st.info("تم طلب تحويل المحادثة لموظف خدمة العملاء.")
                if result.get("error"):
                    st.warning(f"حصل خطأ أثناء توليد الرد: {result['error']}")
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except (requests.RequestException, RuntimeError, ValueError) as exc:
                error_text = f"حصلت مشكلة في الاتصال بالـ Backend: {exc}"
                st.error(error_text)
                st.session_state.messages.append({"role": "assistant", "content": error_text})

st.divider()
st.subheader("أو اتكلمي مع المساعد 🎤")
recording = st.audio_input("اضغطي وسجّلي رسالتك")

if recording is not None:
    st.audio(recording)
    if st.button("إرسال التسجيل", type="primary"):
        st.session_state.messages.append({"role": "user", "content": "🎤 رسالة صوتية"})
        with st.chat_message("assistant"):
            transcript_placeholder = st.empty()
            answer_placeholder = st.empty()
            status_placeholder = st.empty()
            audio_parts: list[bytes] = []
            text_parts: list[str] = []
            transcript_text = ""
            start_time = time.perf_counter()
            timings = {}

            try:
                with st.spinner("بسمع التسجيل وبجهز الرد..."):
                    response = requests.post(
                        f"{API_BASE_URL}/api/voice/chat",
                        data={"session_id": st.session_state.session_id},
                        files={"audio": ("recording.wav", recording.getvalue(), "audio/wav")},
                        stream=True,
                        timeout=(15, 180),
                    )
                    if not response.ok:
                        raise RuntimeError(api_error(response))

                    for raw_line in response.iter_lines(decode_unicode=True):
                        if not raw_line:
                            continue
                        if isinstance(raw_line, bytes):
                            raw_line = raw_line.decode("utf-8")
                        try:
                            event = json.loads(raw_line)
                        except json.JSONDecodeError:
                            continue

                        event_type = event.get("type")
                        if event_type in {"transcript", "text_chunk", "audio_chunk"} and event_type not in timings:
                            timings[event_type] = time.perf_counter() - start_time
                        if event_type == "transcript":
                            transcript_text = event.get("text", "")
                            transcript_placeholder.markdown(
                                f"**الكلام اللي اتعرف عليه:** {transcript_text or 'مش واضح'}"
                            )
                        elif event_type == "text_chunk":
                            text_parts.append(event.get("text", ""))
                            answer_placeholder.markdown("".join(text_parts))
                        elif event_type == "audio_chunk":
                            encoded = event.get("data")
                            if encoded:
                                audio_parts.append(base64.b64decode(encoded))
                        elif event_type == "tool_status":
                            detail = event.get("message") or event.get("tool") or "المساعد بينفذ إجراء"
                            status_placeholder.caption(f"⚙️ {detail}")
                        elif event_type == "escalation":
                            status_placeholder.info("تم طلب تحويل المحادثة لموظف خدمة العملاء.")
                        elif event_type in {"error", "tts_error"}:
                            status_placeholder.warning(event.get("message", "حصل خطأ أثناء معالجة الصوت."))

                if timings:
                    st.caption(
                        f"⏱️ التعرف على الكلام: {timings.get('transcript', 0):.2f} ث | "
                        f"أول نص: {timings.get('text_chunk', 0):.2f} ث | "
                        f"أول صوت: {timings.get('audio_chunk', 0):.2f} ث"
                    )
                final_answer = "".join(text_parts).strip() or "تم استلام التسجيل."
                st.session_state.messages.append({"role": "assistant", "content": final_answer})
                if audio_parts:
                    combined_audio = b"".join(audio_parts)
                    st.audio(combined_audio, format="audio/mpeg")
                    st.session_state.messages[-1]["audio"] = combined_audio
                if transcript_text:
                    st.session_state.messages[-1]["transcript"] = transcript_text
            except (requests.RequestException, RuntimeError, ValueError) as exc:
                error_text = f"حصلت مشكلة أثناء إرسال التسجيل: {exc}"
                st.error(error_text)
                st.session_state.messages.append({"role": "assistant", "content": error_text})