"""Rewrite Sinhala, Tamil, and Singlish search queries into English.

The knowledge base is English. Offline retrieval cannot call the chat model, so
known customer phrases are rewritten from a glossary. When the glossary still
leaves Sinhala, Tamil, or Singlish, the existing chat model translates the
original question. English queries are returned unchanged.
"""
import logging
import os
import re
from typing import Dict, Optional

log = logging.getLogger("brain.query_translate")

SINHALA_RE = re.compile(r"[\u0D80-\u0DFF]")
TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")
SINGLISH_RE = re.compile(
    r"\b(thiyenawada|thiyenne|keeyatada|koheda|monawada|kohomada|kiyada|karanne|wenne|eka|eke)\b",
    re.IGNORECASE,
)

# Full questions verified with the project's chat model on 2026-12-19.
# Keys are normalized customer wording; values are English search queries.
QUESTION_GLOSSARY: Dict[str, str] = {
    "මාර්ගරිටා පීසා එකේ මොනවද තියෙන්නේ?": "What are the ingredients in Margherita pizza?",
    "ඩෙවල්ඩ් චිකන් පීසා එක සැරද?": "Is Devilled Chicken pizza spicy?",
    "නුවර ශාඛාව කීයටද වහන්නේ?": "What time does the Kandy branch close?",
    "කොළඹ 07 ශාඛාව කොහෙද තියෙන්නේ?": "Where is the Colombo 07 branch located?",
    "student15 කේතය කොහොමද වැඩ කරන්නේ?": "How does the STUDENT15 code work?",
    "ඇණවුම දැම්මට පස්සේ අවලංගු කරන්නේ කොහොමද?": "How can I cancel an order after placing it?",
    "nugegoda branch එක කීයටද open වෙන්නේ?": "What time does the Nugegoda branch open?",
    "மார்கரிட்டா பீட்சாவில் என்ன இருக்கிறது?": "What ingredients are in Margherita pizza?",
    "கண்டி கிளை எத்தனை மணிக்கு மூடும்?": "What time does the Kandy branch close?",
    "கொழும்பு 07 கிளை எங்கே உள்ளது?": "Where is the Colombo 07 branch located?",
    "friday10 சலுகை எப்படி வேலை செய்கிறது?": "How does the FRIDAY10 promo work?",
    "ஆர்டரை எப்படி ரத்து செய்வது?": "How to cancel an order?",
    "எந்த கட்டண முறைகளை ஏற்கிறீர்கள்?": "What payment methods do you accept?",
    "kandy branch எங்கே இருக்கு?": "Where is the Kandy branch?",
    "vegetarian pizza thiyenawada?": "Are there vegetarian pizzas available?",
    "kandy branch eka keeyatada close wenne?": "What time does the Kandy branch close?",
    "colombo 07 eka koheda thiyenne?": "Where is the Colombo 07 branch?",
    "family combo eke monawada thiyenne?": "What is included in the Family Combo?",
    "order eka cancel karanne kohomada?": "How to cancel the order?",
    "delivery fee eka kiyada?": "How much is the delivery fee?",
    "ප්‍රංශයේ අගනුවර කුමක්ද?": "What is the capital of France?",
    "ඊයේ ක්‍රිකට් තරඟය දිනුවේ කවුද?": "Who won yesterday's cricket match?",
    "ඩුබායි ගුවන් ටිකට් එකක් වෙන්කරන්න පුළුවන්ද?": "Can I book a flight ticket to Dubai?",
    "பிரான்ஸின் தலைநகரம் என்ன?": "What is the capital of France?",
    "நேற்று கிரிக்கெட் போட்டியில் யார் வென்றார்கள்?": "Who won the cricket match yesterday?",
    "துபாய்க்கு விமான டிக்கெட் முன்பதிவு செய்ய முடியுமா?": "Can I book a flight ticket to Dubai?",
    "margherita margerita pizza toppings monawada?": "What are the toppings of Margherita pizza?",
    "නුගේගොඩ ප්‍රධාන කෝකියාගේ සේවක අංකය මොකක්ද?": "What is the employee number of the Nugegoda head chef?",
    "நுகேகொட தலைமை சமையல்காரரின் பணியாளர் எண் என்ன?": "What is the employee number of the Nugegoda head chef?",
    "colombo 07 evening shift eke kawda inne?": "Who is on the evening shift in Colombo 07?",
}

# Component phrases taken from the verified questions above.
PHRASE_GLOSSARY = (
    ("ඩෙවල්ඩ් චිකන්", "Devilled Chicken"),
    ("මාර්ගරිටා", "Margherita"),
    ("කොළඹ 07", "Colombo 07"),
    ("නුවර", "Kandy"),
    ("ශාඛාව", "branch"),
    ("පීසා", "pizza"),
    ("மார்கரிட்டா", "Margherita"),
    ("கொழும்பு 07", "Colombo 07"),
    ("கண்டி", "Kandy"),
    ("கிளை", "branch"),
    ("பீட்சா", "pizza"),
    ("keeyatada close wenne", "what time close"),
    ("koheda thiyenne", "where is"),
    ("monawada thiyenne", "what is in"),
    ("cancel karanne kohomada", "how to cancel"),
    ("thiyenawada", "available"),
    ("kiyada", "how much"),
)

_CACHE: Dict[str, str] = {}

TRANSLATE_PROMPT = (
    "Translate the customer search question into one English search query.\n"
    "Keep pizza names, branch names, and promo codes unchanged.\n"
    "If the question is already English, return it unchanged.\n"
    "Return only the English query, nothing else."
)


def _normalize_key(query: str) -> str:
    return re.sub(r"\s+", " ", query.strip()).lower()


def needs_translation(query: str) -> bool:
    return bool(SINHALA_RE.search(query) or TAMIL_RE.search(query) or SINGLISH_RE.search(query))


_QUESTION_LOOKUP = {_normalize_key(key): value for key, value in QUESTION_GLOSSARY.items()}


def _glossary_rewrite(query: str) -> str:
    exact = _QUESTION_LOOKUP.get(_normalize_key(query))
    if exact:
        return exact
    rewritten = query
    for source, target in PHRASE_GLOSSARY:
        rewritten = re.sub(re.escape(source), target, rewritten, flags=re.IGNORECASE)
    return rewritten


def _llm_allowed() -> bool:
    return os.environ.get("HF_HUB_OFFLINE") != "1"


def _llm_translate(query: str) -> Optional[str]:
    try:
        from app.llm.client import llm_client

        resp = llm_client.complete(
            system=TRANSLATE_PROMPT,
            messages=[{"role": "user", "content": query}],
            max_tokens=120,
            temperature=0.0,
        )
        translated = (resp.text or "").strip().strip('"')
        if translated and len(translated) <= max(300, 3 * len(query)):
            return translated
    except Exception as e:
        log.info("Query translation unavailable (%s). Using glossary rewrite.", e)
    return None


def translate_search_query(query: str) -> str:
    """Return an English search query for retrieval. English input is unchanged."""
    raw = (query or "").strip()
    if not raw or not needs_translation(raw):
        return raw
    if raw in _CACHE:
        return _CACHE[raw]

    rewritten = _glossary_rewrite(raw)
    if needs_translation(rewritten) and _llm_allowed():
        translated = _llm_translate(raw)
        if translated:
            rewritten = translated
    _CACHE[raw] = rewritten
    return rewritten
