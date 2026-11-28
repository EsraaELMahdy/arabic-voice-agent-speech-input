from agent import clean_for_speech, customer_said, pop_chunks, recipient_given_by_customer


def test_splits_at_sentence_end_and_keeps_rest():
    chunks, rest = pop_chunks("أهلاً بيك. ازاي أساعدك", is_first=False)
    assert chunks == ["أهلاً بيك."] and rest.strip() == "ازاي أساعدك"


def test_first_chunk_may_end_at_comma_when_long_enough():
    chunks, rest = pop_chunks("تمام جداً يا فندم وأنا آسف على التأخير، هبعتلك الفاتورة دلوقتي", is_first=True)
    assert chunks == ["تمام جداً يا فندم وأنا آسف على التأخير،"] and rest.strip() == "هبعتلك الفاتورة دلوقتي"
    short, rest = pop_chunks("أيوه، تمام", is_first=True)
    assert short == [] and rest == "أيوه، تمام"


def test_decimal_numbers_and_times_are_not_split():
    chunks, rest = pop_chunks("السعر 2.5 جنيه والميعاد 9:30 صباحاً.", is_first=True)
    assert chunks == ["السعر 2.5 جنيه والميعاد 9:30 صباحاً."] and rest == ""


def test_trailing_digit_dot_waits_for_more_text():
    assert pop_chunks("الباقة 2.", is_first=False) == ([], "الباقة 2.")


def test_clean_for_speech_removes_markdown():
    assert clean_for_speech("**مرحبا** #1") == "مرحبا 1"


def test_customer_said_lexicon():
    assert customer_said("لأ متبعتش أي حاجة", "send_email") == "no"
    assert customer_said("أيوه ابعته", "send_email") == "yes"
    assert customer_said("تمام بس لأ", "send_email") == "no"
    assert customer_said("ماشي", "send_telegram") == "yes"
    assert customer_said("ممكن", "send_email") == "unclear"
    assert customer_said("أيوه ابعتها على تليجرام", "send_email") == "unclear"
    assert customer_said("أيوه ابعتها على تليجرام", "send_telegram") == "yes"


def test_recipient_must_come_from_the_customer():
    assert recipient_given_by_customer("ali@example.com", ["ابعت إيميل ل ali@example.com"])
    assert recipient_given_by_customer("ali@example.com", ["ali at example dot com"])
    assert recipient_given_by_customer("@nile_user", ["تليجرام nile_user"])
    assert not recipient_given_by_customer("boss@company.com", ["ابعت إيميل ل ali@example.com"])
