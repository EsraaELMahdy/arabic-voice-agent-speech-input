"""FICTIONAL demo knowledge base for a made-up internet provider ("Nile Net").

Replace FAQ_ENTRIES with the real company information when it is available.
The whole list is put in the system prompt (it is small). Entries that have a "match" key can also
be answered by the FAQ fast path, which skips the LLM for clear, simple questions (see find_faq_answer).
"""
import re

COMPANY_NAME = "نايل نت (شركة وهمية للتجربة)"


def normalize_arabic(text: str) -> list[str]:
    """Lowercase, drop diacritics, unify alef/ya/ta-marbuta, split into words."""
    text = re.sub(r"[\u064B-\u065F\u0640]", "", text.lower())
    text = re.sub("[أإآ]", "ا", text).replace("ى", "ي").replace("ة", "ه")
    return re.findall(r"\w+", text)


# "match" = list of word groups. A question matches when EVERY group has at least one of its words
# (exact words, written in normalized form: no hamza, ة -> ه). Only add "match" to entries whose
# answer is complete and safe to give without any context.
FAQ_ENTRIES = [
    {"q": "مواعيد خدمة العملاء",
     "a": "خدمة العملاء شغالة كل يوم من 9 الصبح لحد 9 بالليل، ما عدا الجمعة.",
     "match": [["مواعيد", "ميعاد", "ساعات", "امتي", "دوام", "شغالين", "بتفتحوا"],
               ["شغل", "عمل", "خدمه", "عملاء", "دوام", "شغالين", "بتفتحوا", "بتقفلوا", "فتح"]]},
    {"q": "الباقات والأسعار",
     "a": "فيه 3 باقات: الأساسية 50 ميجا بـ 250 جنيه في الشهر، والمتوسطة 100 ميجا بـ 400 جنيه، "
          "والمتقدمة 200 ميجا بـ 600 جنيه.",
     "match": [["باقه", "باقات", "خدمات", "اسعار", "سعر"]]},
    {"q": "طرق الدفع",
     "a": "تقدر تدفع الفاتورة من تطبيق نايل نت، أو من أي فرع، أو من منافذ الدفع الإلكتروني.",
     "match": [["ادفع", "ادفعها", "ندفع", "دفع", "سداد", "اسدد"]]},
    {"q": "ميعاد الفاتورة",
     "a": "الفاتورة بتتحسب أول كل شهر، وعندك لحد يوم 10 تدفع من غير غرامة.",
     "match": [["فاتوره", "فاتورتي"], ["بتتحسب", "بتنزل", "تاريخ", "ميعاد", "مواعيد", "امتي"]]},
    {"q": "الإنترنت بطيء أو واقع",
     "a": "أول حاجة افصل الراوتر من الكهربا دقيقة وبعدين شغله. لو المشكلة فضلت، "
          "نسجل بلاغ عطل وفني بيزورك خلال 48 ساعة."},
    {"q": "نقل الخط لعنوان جديد",
     "a": "نقل الخط بيتم من الفرع أو من التطبيق، وبياخد من 3 لـ 5 أيام عمل."},
    {"q": "إلغاء الاشتراك",
     "a": "إلغاء الاشتراك بيتم من خلال مندوب خدمة العملاء بس، مش من المساعد الصوتي."},
]

# Questions containing any of these words are never fast-pathed (complaints, changes, negations...).
# Exact-prefix check, normalized form. They go to the LLM, which handles context and tone.
FAST_PATH_BLOCK_PREFIXES = ("مشكل", "شكو", "زعل", "غلط", "واقع", "بطي", "راوتر", "فني", "غير", "الغ", "ترق",
                            "عدل", "اغير", "اعدل", "اترق", "مش", "ليه", "اشتر", "نقل")
FAST_PATH_MAX_WORDS = 8


def format_knowledge() -> str:
    lines = [f"Company: {COMPANY_NAME}"]
    for entry in FAQ_ENTRIES:
        lines.append(f"- Q: {entry['q']}\n  A: {entry['a']}")
    return "\n".join(lines)


def _strip_article(word: str) -> str:
    return word[2:] if word.startswith("ال") and len(word) > 4 else word


def find_faq_answer(text: str) -> str | None:
    """Return the FAQ answer if the question clearly matches exactly ONE fast-path entry, else None
    (None = let the LLM handle it). Deliberately conservative: a wrong fast answer is worse than a slow one."""
    words = [_strip_article(w) for w in normalize_arabic(text)]
    if not words or len(words) > FAST_PATH_MAX_WORDS:
        return None
    if any(w.startswith(FAST_PATH_BLOCK_PREFIXES) for w in words):
        return None
    hits = [e for e in FAQ_ENTRIES if "match" in e and all(any(w in group for w in words) for group in e["match"])]
    return hits[0]["a"] if len(hits) == 1 else None
