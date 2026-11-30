"""Shared helpers: text normalisation, script/language detection, constants."""
import re
import unicodedata

HELPLINE = "1800-180-1551"  # Kisan Call Centre (toll free)

SYSTEM_T1 = (
    "Extract structured data from the farmer's question. Reply with JSON only: "
    '{"crop": ..., "query_category": ..., "specific_entity": ...}'
)
SYSTEM_T2 = (
    "Answer the farmer's question in the same language, in 80 words or fewer, using ONLY the "
    "reference snippet. Never give a chemical dose, concentration or waiting period that is not "
    "in the snippet. If the snippet does not support an answer, say you do not know and tell the "
    "farmer to contact the nearest KVK or the Kisan Call Centre (" + HELPLINE + ")."
)

# "I don't know + where to get help" templates (the helpline is INSIDE the answer, as required)
IDK = {
    "hi": "मुझे इस सवाल का सही जवाब नहीं पता। कृपया अपने नज़दीकी कृषि विज्ञान केंद्र (KVK) या किसान कॉल सेंटर " + HELPLINE + " पर संपर्क करें।",
    "gu": "મને આ પ્રશ્નનો સાચો જવાબ ખબર નથી. કૃપા કરીને તમારા નજીકના કૃષિ વિજ્ઞાન કેન્દ્ર (KVK) અથવા કિસાન કોલ સેન્ટર " + HELPLINE + " પર સંપર્ક કરો.",
    "mr": "मला या प्रश्नाचे योग्य उत्तर माहीत नाही. कृपया जवळच्या कृषी विज्ञान केंद्र (KVK) किंवा किसान कॉल सेंटर " + HELPLINE + " शी संपर्क साधा.",
    "en": "I do not know the correct answer to this. Please contact your nearest KVK or the Kisan Call Centre " + HELPLINE + ".",
}
HELP_SUFFIX = {
    "hi": " अधिक जानकारी के लिए नज़दीकी KVK या किसान कॉल सेंटर " + HELPLINE + " पर संपर्क करें।",
    "gu": " વધુ માહિતી માટે નજીકના KVK અથવા કિસાન કોલ સેન્ટર " + HELPLINE + " પર સંપર્ક કરો.",
    "mr": " अधिक माहितीसाठी जवळचे KVK किंवा किसान कॉल सेंटर " + HELPLINE + " शी संपर्क साधा.",
    "en": " For more help contact your nearest KVK or the Kisan Call Centre " + HELPLINE + ".",
}
# phrases the abstention detector looks for (one per template above, plus common variants)
IDK_MARKERS = ["नहीं पता", "ખબર નથી", "माहीत नाही", "do not know", "don't know", "not sure"]

_URL = re.compile(r"https?://\S+|www\.\S+")
_WS = re.compile(r"\s+")


def normalise(text) -> str:
    """NFKC, lowercase, strip URLs, collapse whitespace. Used for cleaning AND dedup/contamination."""
    if text is None:
        return ""
    t = unicodedata.normalize("NFKC", str(text)).lower()
    t = _URL.sub(" ", t)
    t = t.replace("‌", "").replace("‍", "")  # ZWNJ / ZWJ
    return _WS.sub(" ", t).strip()


def script_of(text: str) -> str:
    """'devanagari' | 'gujarati' | 'roman' | 'mixed' | 'other' by letter counts."""
    dev = guj = lat = 0
    for ch in text:
        o = ord(ch)
        if 0x0900 <= o <= 0x097F:
            dev += 1
        elif 0x0A80 <= o <= 0x0AFF:
            guj += 1
        elif ch.isascii() and ch.isalpha():
            lat += 1
    total = dev + guj + lat
    if total == 0:
        return "other"
    if lat / total >= 0.8:
        return "roman"
    if dev / total >= 0.8:
        return "devanagari"
    if guj / total >= 0.8:
        return "gujarati"
    return "mixed"


def lang_from_state(state: str, script: str) -> str:
    """KCC has no language column. Approximate: script first, then state. Document this as a limitation."""
    s = (state or "").lower()
    if script == "gujarati" or "gujarat" in s:
        return "gu"
    if "maharashtra" in s:
        return "mr"
    return "hi"


def lang_from_answer(state: str, answer: str):
    """Real KCC: QueryText is mostly English, KccAns is in the regional language. So the language of a record
    is read from the ANSWER's script. Returns 'gu' | 'mr' | 'hi' | None (None = not Hindi/Gujarati/Marathi)."""
    dev = sum(1 for c in answer if 0x0900 <= ord(c) <= 0x097F)
    guj = sum(1 for c in answer if 0x0A80 <= ord(c) <= 0x0AFF)
    letters = sum(1 for c in answer if c.isalpha()) or 1
    if (dev + guj) / letters < 0.5:
        return None
    if guj > dev:
        return "gu"
    return "mr" if "maharashtra" in (state or "").lower() else "hi"


def native_or_roman(script: str) -> str:
    return "roman" if script == "roman" else "native"
