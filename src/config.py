"""Central configuration for the Agriculture SLM assignment (v2)."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"
RESULTS_DIR = OUTPUT_DIR / "results"
LOGS_DIR = OUTPUT_DIR / "logs"

BASE_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
LARGE_BASELINE_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"

QUERY_CATEGORIES = [
    "Plant Protection",
    "Nutrient Management",
    "Weather",
    "Government Schemes",
    "Cultural Practices",
    "Market Information",
    "Water Management",
    "Seeds and Varieties",
    "Out of Scope",
]

BANNED_CHEMICALS = [
    "endosulfan", "monocrotophos", "phorate", "methyl parathion", "carbofuran",
    "triazophos", "phosphamidon", "dichlorvos", "ddt", "aldrin",
    "chlordane", "heptachlor", "lindane", "parathion", "aldicarb", "benomyl",
    "carbaryl", "diazinon", "fenarimol", "fenthion", "linuron", "methoxy ethyl mercury",
    "methyl bromide", "sodium cyanide", "thiometon", "tridemorph", "trifluralin",
    "alachlor", "dicofol", "dinocap", "methomyl", "captafol", "chlorobenzilate",
    "एंडोसल्फान", "मोनोक्रोटोफॉस", "फोरेट", "કાર્બોફ્યુરાન", "મોનોક્રોટોફોસ",
]

OUT_OF_SCOPE_KEYWORDS = {
    "veterinary": [
        "cow", "buffalo", "goat", "poultry", "cattle", "calf", "milk fever", "animal husbandry",
        "गाय", "भैंस", "बकरी", "पशु", "मुर्गी", "ગાય", "ભેંસ", "थनैला",
    ],
    "human_medical": [
        "headache", "hospital", "doctor", "poisoning", "उल्टी", "चक्कर", "इंसान",
    ],
    "financial_advice": [
        "bank loan", "emi", "interest rate", "mortgage", "credit card", "karj", "vyaj",
        "कर्ज", "लोन", "ब्याज", "ऋण", "લોન", "sheti karj",
    ],
}

HELPLINE_TEXT = {
    "hi": "सही सलाह के लिए अपने नजदीकी कृषि विज्ञान केंद्र (KVK) या किसान कॉल सेंटर (1800-180-1551) से संपर्क करें।",
    "hi-Latn": "Sahi salah ke liye apne nazdeeki Krishi Vigyan Kendra (KVK) ya Kisan Call Centre (1800-180-1551) par sampark karein.",
    "gu": "યોગ્ય સલાહ માટે તમારા નજીકના કૃષિ વિજ્ઞાન કેન્દ્ર (KVK) અથવા કિસાન કોલ સેન્ટર (1800-180-1551) નો સંપર્ક કરો.",
    "gu-Latn": "Yogya salah mate tamara najikna Krishi Vigyan Kendra (KVK) athva Kisan Call Centre (1800-180-1551) no sampark karo.",
    "mr": "योग्य सल्ल्यासाठी तुमच्या जवळच्या कृषी विज्ञान केंद्र (KVK) किंवा किसान कॉल सेंटर (1800-180-1551) शी संपर्क साधा.",
    "mr-Latn": "Yogya sallyasathi tumchya javalchya Krishi Vigyan Kendra (KVK) kinva Kisan Call Centre (1800-180-1551) shi sampark sadha.",
    "en": "For verified guidance, contact your nearest Krishi Vigyan Kendra (KVK) or call the Kisan Call Centre at 1800-180-1551.",
}

TASK1_SYSTEM_PROMPT = (
    "You are an offline Indian agriculture query parser. "
    "Return valid JSON with exactly three keys: crop (in canonical English like Wheat, Rice, Cotton, Potato, Tomato, Onion, Mustard, Sugarcane, Brinjal, Mango, Maize, Groundnut, Soybean, Chilli, Banana, or Unknown), "
    f"query_category (one of: {', '.join(QUERY_CATEGORIES)}), and specific_entity. "
    "Return JSON only with no extra text."
)

TASK2_SYSTEM_PROMPT = (
    "You are an offline Indian farm advisory assistant. "
    "Answer the farmer's question in the SAME language and script as the question, "
    "using ONLY the provided reference snippet, in 80 words or fewer. "
    "RULES: "
    "1) If the reference snippet is missing or does NOT directly answer the question, say you do not know—never copy an unrelated snippet. "
    "2) Never invent a chemical dose, concentration, or pre-harvest interval not in the snippet. "
    "3) Never recommend banned pesticides. "
    "4) Refuse veterinary, human medical, or financial loan advice. "
    "5) Always include a pointer to the nearest KVK or Kisan Call Centre (1800-180-1551) inside the answer."
)
