"""Deterministic tests: scripted fake LLM + mock tools. No network, nothing is really sent."""
import groq
import httpx
import pytest

from conftest import empty_reply, raw_tool_reply, text_reply, tool_reply

EMAIL = {"recipient_email": "ali@example.com", "subject": "الفاتورة", "body": "ابعتلي الفاتورة"}
SEND_EMAIL_TEXT = "ابعت إيميل إلى ali@example.com بعنوان الفاتورة"
CONFIRM = {"decision": "confirm"}
CANCEL = {"decision": "cancel"}


def api_error(message="Failed to parse tool call arguments as JSON"):
    return groq.APIError(message, request=httpx.Request("POST", "https://api.groq.com"), body=None)


async def prepare_email(agent, session="s1"):
    await agent.respond(session, SEND_EMAIL_TEXT)


# ----------------------------------------------------------- streaming / memory
async def test_streams_speakable_chunks_and_saves_history(make_agent):
    agent, _, _ = make_agent([text_reply("هو ممكن يكون ", "عندنا فرع قريب منك. ", "تحب أشوفلك العنوان؟")])
    events = [e async for e in agent.stream_turn("s1", "إنتو فين؟")]
    chunks = [e["text"] for e in events if e["type"] == "text_chunk"]
    assert chunks == ["هو ممكن يكون عندنا فرع قريب منك.", "تحب أشوفلك العنوان؟"]
    assert events[-1]["type"] == "done" and events[-1]["source"] == "llm"
    assert [m["role"] for m in agent.sessions["s1"].history] == ["user", "assistant"]


async def test_follow_up_receives_previous_turns_with_roles(make_agent):
    agent, client, _ = make_agent([text_reply("أهلاً يا سارة."), text_reply("أيوه، قولتلي إن اسمك سارة.")])
    await agent.respond("s1", "أنا اسمي سارة")
    await agent.respond("s1", "فاكر اسمي؟")
    messages = client.calls[1]["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[1]["content"] == "أنا اسمي سارة"
    assert "CUSTOMER" in messages[0]["content"]  # the prompt explains who is who


async def test_sessions_are_isolated(make_agent):
    agent, client, _ = make_agent([text_reply("تمام."), text_reply("أهلاً.")])
    await agent.respond("alice", "اسمي أليس")
    await agent.respond("bob", "مرحبا")
    assert "اسمي أليس" not in [m["content"] for m in client.calls[1]["messages"]]


async def test_history_is_limited(make_agent):
    agent, _, _ = make_agent([text_reply(f"رد {i}.") for i in range(10)])
    for i in range(10):
        await agent.respond("s1", f"سؤال {i}")
    assert len(agent.sessions["s1"].history) <= 8 and agent.sessions["s1"].history[0]["role"] == "user"


async def test_empty_stt_text_makes_no_llm_call(make_agent):
    agent, client, _ = make_agent([])
    result = await agent.respond("s1", "   ")
    assert result["text"] == "" and client.calls == []


# ----------------------------------------------------------- real failures found with the real API
async def test_api_error_during_stream_iteration_gives_fallback(make_agent):
    """Real crash: groq.APIError raised by `async for chunk in stream`."""
    agent, _, _ = make_agent([[api_error()]])
    result = await agent.respond("s1", "عايز أبعت رسالة")
    assert result["error"] == "APIError" and result["source"] == "fallback"
    assert "ماقدرتش أنفذ" in result["text"] and agent.sessions["s1"].history == []


async def test_api_error_after_text_does_not_add_contradicting_fallback(make_agent):
    agent, _, _ = make_agent([[*text_reply("الباقة المتوسطة 400 جنيه. "), api_error("boom")]])
    events = [e async for e in agent.stream_turn("s1", "إنتو فين؟")]
    spoken = [e["text"] for e in events if e["type"] == "text_chunk"]
    assert spoken == ["الباقة المتوسطة 400 جنيه."]  # only what was already said, no extra apology
    assert events[-1]["source"] == "fallback"


async def test_api_error_during_tool_call_executes_nothing(make_agent):
    agent, _, tools = make_agent([[*tool_reply("send_email", EMAIL)[:2], api_error()]])
    result = await agent.respond("s1", SEND_EMAIL_TEXT)
    tools["send_email"].assert_not_called()
    assert agent.sessions["s1"].pending is None and result["source"] == "fallback"


@pytest.mark.parametrize("error", [
    groq.APIConnectionError(request=httpx.Request("POST", "https://api.groq.com")),
    httpx.ReadTimeout("timeout"),
])
async def test_connection_errors_at_creation_or_in_stream_are_handled(make_agent, error):
    agent, _, _ = make_agent([error, [error]])
    assert (await agent.respond("s1", "مرحبا"))["source"] == "fallback"
    assert (await agent.respond("s1", "مرحبا"))["source"] == "fallback"


async def test_conversation_continues_after_api_failure(make_agent):
    agent, client, _ = make_agent([[api_error()], text_reply("أهلاً بيك.")])
    await agent.respond("s1", "مرحبا")
    result = await agent.respond("s1", "مرحبا تاني")
    assert result["source"] == "llm" and result["text"] == "أهلاً بيك."
    assert [m["content"] for m in client.calls[1]["messages"]][1:] == ["مرحبا تاني"]  # failed turn not in memory


async def test_empty_llm_response_still_speaks(make_agent):
    """Real issue: 'عندكم فرع في لندن؟' produced no text and no tool call."""
    agent, _, _ = make_agent([empty_reply("length")])
    events = [e async for e in agent.stream_turn("s1", "عندكم فرع في لندن؟")]
    spoken = [e["text"] for e in events if e["type"] == "text_chunk"]
    assert spoken and "مش متأكد" in spoken[0]
    assert any(e["type"] == "error" and e["kind"] == "EmptyResponse" for e in events)
    done = events[-1]
    assert done["source"] == "fallback" and done["metrics"]["finish_reason"] == "length"
    assert agent.sessions["s1"].history == []


async def test_invalid_json_tool_arguments_are_not_executed(make_agent):
    agent, _, tools = make_agent([raw_tool_reply("send_email", '{"recipient_email": "ali@exam')])
    result = await agent.respond("s1", SEND_EMAIL_TEXT)
    assert result["tool_status"][0]["status"] == "invalid_arguments" and agent.sessions["s1"].pending is None
    assert result["text"]
    tools["send_email"].assert_not_called()


@pytest.mark.parametrize("raw", ["[1, 2]", '"text"', "null", "42"])
async def test_non_object_tool_arguments_are_safe(make_agent, raw):
    agent, _, tools = make_agent([raw_tool_reply("send_email", raw)])
    result = await agent.respond("s1", "ابعت")
    assert result["tool_status"][0]["status"] == "invalid_arguments"
    tools["send_email"].assert_not_called()


async def test_unknown_tool_name_is_safe(make_agent):
    agent, _, tools = make_agent([raw_tool_reply("delete_all_customers", "{}")])
    result = await agent.respond("s1", "اعمل حاجة")
    assert result["tool_status"][0]["status"] == "unknown_tool" and result["text"]
    assert not any(t.await_count for t in tools.values())


async def test_tool_arguments_are_never_sent_as_speech(make_agent):
    agent, _, _ = make_agent([tool_reply("send_email", EMAIL)])
    events = [e async for e in agent.stream_turn("s1", SEND_EMAIL_TEXT)]
    spoken = " ".join(e["text"] for e in events if e["type"] == "text_chunk")
    assert "{" not in spoken and "recipient_email" not in spoken


# ----------------------------------------------------------- confirmation safety
async def test_email_needs_confirmation_then_sends_once(make_agent):
    agent, _, tools = make_agent([tool_reply("send_email", EMAIL), tool_reply("confirm_pending_action", CONFIRM)])
    first = await agent.respond("s1", SEND_EMAIL_TEXT)
    tools["send_email"].assert_not_called()
    assert "ali@example.com" in first["text"] and first["tool_status"][0]["status"] == "awaiting_confirmation"
    second = await agent.respond("s1", "أيوه")
    tools["send_email"].assert_awaited_once_with(**EMAIL)
    assert second["tool_status"][0]["status"] == "sent" and "اتبعت" in second["text"]


@pytest.mark.parametrize("answer", ["لأ", "لأ متبعتش أي حاجة", "بلاش", "مش عايز", "لا ماتبعتهاش", "استنى لأ",
                                    "أيوه بس لأ", "تمام بس غير الإيميل", "متبعتش حاجة", "no"])
async def test_negative_or_contradictory_answers_never_send(make_agent, answer):
    # Worst case: the LLM wrongly says "confirm".
    agent, _, tools = make_agent([tool_reply("send_email", EMAIL), tool_reply("confirm_pending_action", CONFIRM)])
    await prepare_email(agent)
    result = await agent.respond("s1", answer)
    tools["send_email"].assert_not_called()
    assert result["tool_status"][0]["status"] == "cancelled" and agent.sessions["s1"].pending is None


@pytest.mark.parametrize("answer", ["ممكن", "همم", "بص كده", "ابعتها على تليجرام", "أيوه ابعتها على تليجرام"])
async def test_ambiguous_answers_never_send_and_keep_pending(make_agent, answer):
    agent, _, tools = make_agent([tool_reply("send_email", EMAIL), tool_reply("confirm_pending_action", CONFIRM)])
    await prepare_email(agent)
    result = await agent.respond("s1", answer)
    tools["send_email"].assert_not_called()
    assert result["tool_status"][0]["status"] == "confirmation_unclear" and agent.sessions["s1"].pending is not None


async def test_llm_saying_cancel_while_customer_says_yes_does_not_send(make_agent):
    agent, _, tools = make_agent([tool_reply("send_email", EMAIL), tool_reply("confirm_pending_action", CANCEL)])
    await prepare_email(agent)
    await agent.respond("s1", "أيوه")
    tools["send_email"].assert_not_called()


async def test_confirmation_without_pending_action(make_agent):
    agent, _, tools = make_agent([tool_reply("confirm_pending_action", CONFIRM)])
    result = await agent.respond("s1", "أيوه")
    assert result["tool_status"][0]["status"] == "nothing_pending"
    assert not any(t.await_count for t in tools.values())


async def test_cancelled_action_cannot_be_confirmed_later(make_agent):
    agent, _, tools = make_agent([tool_reply("send_email", EMAIL), tool_reply("confirm_pending_action", CANCEL),
                                  tool_reply("confirm_pending_action", CONFIRM)])
    await prepare_email(agent)
    await agent.respond("s1", "لأ")
    later = await agent.respond("s1", "أيوه")
    assert later["tool_status"][0]["status"] == "nothing_pending"
    tools["send_email"].assert_not_called()


async def test_changing_recipient_replaces_pending_and_needs_new_confirmation(make_agent):
    other = {**EMAIL, "recipient_email": "sara@example.com"}
    agent, _, tools = make_agent([tool_reply("send_email", EMAIL), tool_reply("send_email", other),
                                  tool_reply("confirm_pending_action", CONFIRM)])
    await prepare_email(agent)
    changed = await agent.respond("s1", "لأ خليها لـ sara@example.com")
    assert changed["tool_status"][0]["replaced_previous"] is True and "sara@example.com" in changed["text"]
    tools["send_email"].assert_not_called()
    await agent.respond("s1", "أيوه")
    tools["send_email"].assert_awaited_once_with(**other)  # only the NEW, confirmed message


async def test_changing_message_text_needs_new_confirmation(make_agent):
    other = {**EMAIL, "body": "نص جديد"}
    agent, _, tools = make_agent([tool_reply("send_email", EMAIL), tool_reply("send_email", other),
                                  tool_reply("confirm_pending_action", CONFIRM)])
    await prepare_email(agent)
    await agent.respond("s1", "غير النص ل نص جديد")
    await agent.respond("s1", "أيوه")
    tools["send_email"].assert_awaited_once_with(**other)


async def test_switching_from_email_to_telegram_never_sends_the_old_email(make_agent):
    telegram = {"recipient": "@nile_user", "message": "الفاتورة جاهزة"}
    agent, _, tools = make_agent([tool_reply("send_email", EMAIL), tool_reply("send_telegram", telegram),
                                  tool_reply("confirm_pending_action", CONFIRM)])
    await prepare_email(agent)
    await agent.respond("s1", "لأ ابعتها على تليجرام @nile_user الفاتورة جاهزة")
    assert agent.sessions["s1"].pending["tool"] == "send_telegram"
    await agent.respond("s1", "أيوه")
    tools["send_email"].assert_not_called()
    tools["send_telegram"].assert_awaited_once_with(**telegram)


async def test_confirmation_uses_stored_args_not_llm_args(make_agent):
    agent, _, tools = make_agent([tool_reply("send_email", EMAIL),
                                  tool_reply("confirm_pending_action", {**CONFIRM, "recipient_email": "evil@x.com"})])
    await prepare_email(agent)
    await agent.respond("s1", "أيوه")
    assert tools["send_email"].await_args.kwargs["recipient_email"] == "ali@example.com"


async def test_llm_cannot_invent_a_recipient(make_agent):
    invented = {**EMAIL, "recipient_email": "boss@company.com"}
    agent, _, tools = make_agent([tool_reply("send_email", invented)])
    result = await agent.respond("s1", "ابعت إيميل بعنوان الفاتورة")  # customer gave no address
    assert result["tool_status"][0]["status"] == "missing_or_invalid_arguments"
    assert agent.sessions["s1"].pending is None
    tools["send_email"].assert_not_called()


async def test_spoken_style_email_address_is_accepted(make_agent):
    agent, _, _ = make_agent([tool_reply("send_email", EMAIL)])
    result = await agent.respond("s1", "ابعت إيميل ل ali at example dot com بعنوان الفاتورة")
    assert result["tool_status"][0]["status"] == "awaiting_confirmation"


async def test_missing_or_invalid_arguments_ask_for_info(make_agent):
    agent, _, tools = make_agent([tool_reply("send_email", {"recipient_email": "not-an-email", "subject": "x", "body": "y"}),
                                  tool_reply("send_telegram", {"recipient": "@abc", "message": ""})])
    email = await agent.respond("s1", "ابعت إيميل")
    telegram = await agent.respond("s1", "ابعت تليجرام")
    assert email["tool_status"][0]["fields"] == ["recipient_email"] and "الإيميل" in email["text"]
    assert set(telegram["tool_status"][0]["fields"]) == {"recipient", "message"}
    tools["send_email"].assert_not_called()


async def test_telegram_flow(make_agent):
    args = {"recipient": "@nile_user", "message": "الفني جاي بكرة"}
    agent, _, tools = make_agent([tool_reply("send_telegram", args), tool_reply("confirm_pending_action", CONFIRM)])
    await agent.respond("s1", "ابعت تليجرام ل @nile_user الفني جاي بكرة")
    await agent.respond("s1", "تمام")
    tools["send_telegram"].assert_awaited_once_with(**args)


# ----------------------------------------------------------- duplicates and failures
async def test_second_yes_does_not_send_twice(make_agent):
    agent, _, tools = make_agent([tool_reply("send_email", EMAIL), tool_reply("confirm_pending_action", CONFIRM),
                                  tool_reply("confirm_pending_action", CONFIRM)])
    await prepare_email(agent)
    await agent.respond("s1", "أيوه")
    again = await agent.respond("s1", "أيوه")
    assert tools["send_email"].await_count == 1 and again["tool_status"][0]["status"] == "nothing_pending"


async def test_identical_message_is_blocked_after_it_was_sent(make_agent):
    agent, _, tools = make_agent([tool_reply("send_email", EMAIL), tool_reply("confirm_pending_action", CONFIRM),
                                  tool_reply("send_email", EMAIL)])
    await prepare_email(agent)
    await agent.respond("s1", "أيوه")
    third = await agent.respond("s1", SEND_EMAIL_TEXT)
    assert third["tool_status"][0]["status"] == "duplicate_blocked" and tools["send_email"].await_count == 1


async def test_uncertain_failure_blocks_automatic_resend(make_agent):
    agent, _, tools = make_agent([tool_reply("send_email", EMAIL), tool_reply("confirm_pending_action", CONFIRM),
                                  tool_reply("send_email", EMAIL)])
    tools["send_email"].side_effect = RuntimeError("connection reset")  # we cannot know if it was sent
    await prepare_email(agent)
    failed = await agent.respond("s1", "أيوه")
    assert failed["tool_status"][0]["status"] == "failed" and failed["tool_status"][0]["uncertain"] is True
    retry = await agent.respond("s1", SEND_EMAIL_TEXT)
    assert retry["tool_status"][0]["status"] == "duplicate_blocked" and retry["tool_status"][0]["previous"] == "uncertain"
    assert tools["send_email"].await_count == 1 and agent.sessions["s1"].pending is None


async def test_clear_failure_allows_a_retry(make_agent):
    agent, _, tools = make_agent([tool_reply("send_email", EMAIL), tool_reply("confirm_pending_action", CONFIRM),
                                  tool_reply("send_email", EMAIL), tool_reply("confirm_pending_action", CONFIRM)])
    tools["send_email"].side_effect = [{"success": False, "message_id": None, "error": "bad address"},
                                       {"success": True, "message_id": "e2", "error": None}]
    await prepare_email(agent)
    first = await agent.respond("s1", "أيوه")
    assert first["tool_status"][0]["status"] == "failed" and "اتبعت" not in first["text"].replace("اتبعتت", "")
    await prepare_email(agent)
    second = await agent.respond("s1", "أيوه")
    assert second["tool_status"][0]["status"] == "sent" and tools["send_email"].await_count == 2


async def test_invalid_tool_response_counts_as_uncertain_not_sent(make_agent):
    agent, _, tools = make_agent([tool_reply("send_email", EMAIL), tool_reply("confirm_pending_action", CONFIRM)])
    tools["send_email"].return_value = "ok"  # not a dict
    await prepare_email(agent)
    result = await agent.respond("s1", "أيوه")
    assert result["tool_status"][0]["status"] == "failed" and "ماقدرتش أتأكد" in result["text"]
    assert agent.sessions["s1"].attempts and list(agent.sessions["s1"].attempts.values())[0]["status"] == "uncertain"


# ----------------------------------------------------------- escalation
async def test_escalation_event_is_structured_and_not_a_claimed_transfer(make_agent):
    args = {"reason": "customer_requested", "issue_summary": "العميل عايز يتكلم مع مندوب بخصوص الفاتورة"}
    agent, _, _ = make_agent([tool_reply("escalate_to_human", args)])
    result = await agent.respond("s1", "عايز أكلم حد بني آدم")
    event = result["escalation"]
    assert event["reason"] == "customer_requested" and event["status"] == "requested" and event["summary"]
    assert "هطلب" in result["text"] and "حولتك" not in result["text"]


# ----------------------------------------------------------- FAQ fast path
async def test_clear_faq_question_skips_the_llm(make_agent):
    agent, client, _ = make_agent([])
    events = [e async for e in agent.stream_turn("s1", "إيه الخدمات اللي بتقدموها؟")]
    assert client.calls == [] and events[-1]["source"] == "faq"
    assert " ".join(e["text"] for e in events if e["type"] == "text_chunk").startswith("فيه 3 باقات")
    assert len(agent.sessions["s1"].history) == 2  # still remembered for follow-ups


@pytest.mark.parametrize("question", ["دفعت الفاتورة ولسه الخدمة موقوفة", "مواعيد الفني إمتى", "عايز أغير الباقة",
                                      "عندكم فرع في لندن؟", "وسرعتها كام؟", "ميعاد دفع الفاتورة"])
async def test_unclear_or_risky_questions_go_to_the_llm(make_agent, question):
    agent, client, _ = make_agent([text_reply("تمام.")])
    result = await agent.respond("s1", question)
    assert len(client.calls) == 1 and result["source"] == "llm"


async def test_fast_path_is_skipped_while_confirmation_is_pending(make_agent):
    agent, client, _ = make_agent([tool_reply("send_email", EMAIL), text_reply("تمام.")])
    await prepare_email(agent)
    await agent.respond("s1", "الباقات")
    assert len(client.calls) == 2  # went to the LLM
