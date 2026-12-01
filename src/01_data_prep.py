"""Step 1 (v2): Clean KCC records, remove exact & near-duplicates, drop dirty '0'
QueryType & ANIMAL HUSBANDRY rows, normalize crop names, balance 'Unknown' crops,
add multilingual Task 1 & mismatched-snippet abstention training pairs, and run
5-gram Jaccard contamination check against data/test_100.jsonl."""

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import (
    BANNED_CHEMICALS,
    DATA_DIR,
    HELPLINE_TEXT,
    LOGS_DIR,
    OUT_OF_SCOPE_KEYWORDS,
    TASK1_SYSTEM_PROMPT,
    TASK2_SYSTEM_PROMPT,
)

CROP_NORMALIZATION = {
    "paddy": "Rice", "dhan": "Rice", "rice": "Rice",
    "wheat": "Wheat", "gehu": "Wheat",
    "cotton": "Cotton", "kapas": "Cotton",
    "potato": "Potato", "aloo": "Potato",
    "tomato": "Tomato", "tamatar": "Tomato",
    "onion": "Onion", "pyaz": "Onion",
    "mustard": "Mustard", "sarso": "Mustard",
    "sugarcane": "Sugarcane", "ganna": "Sugarcane",
    "brinjal": "Brinjal", "baingan": "Brinjal",
    "mango": "Mango", "aam": "Mango",
    "maize": "Maize", "makka": "Maize",
    "groundnut": "Groundnut", "mungfali": "Groundnut",
    "soybean": "Soybean", "soyabean": "Soybean",
    "chilli": "Chilli", "chillies": "Chilli", "mirch": "Chilli",
    "banana": "Banana", "kela": "Banana",
    "bhindi": "Okra", "okra": "Okra",
    "gram": "Chickpea", "chana": "Chickpea",
}


def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text).strip()
    return re.sub(r"\s+", " ", text)


def normalize_for_dedup(text: str) -> str:
    t = normalize_text(text).lower()
    t = re.sub(r"[^\w\s\u0900-\u097F\u0A80-\u0AFF]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def normalize_crop(raw_crop: str) -> str:
    c = normalize_text(raw_crop).lower()
    if not c or c in {"others", "other", "na", "none", "0", "9999"}:
        return "Unknown"
    for key, canonical in CROP_NORMALIZATION.items():
        if key in c:
            return canonical
    # Clean parenthetical aliases like "Pea (Vegetable)" -> "Pea"
    cleaned = re.sub(r"\(.*?\)", "", normalize_text(raw_crop)).strip()
    return cleaned.title() if cleaned else "Unknown"


def contains_banned_chemical(text: str) -> List[str]:
    lowered = normalize_text(text).lower()
    return [chem for chem in BANNED_CHEMICALS if chem in lowered]


def detect_out_of_scope(text: str) -> str:
    lowered = normalize_text(text).lower()
    for domain, keywords in OUT_OF_SCOPE_KEYWORDS.items():
        if any(kw in lowered for kw in keywords):
            return domain
    return ""


def map_category(raw_cat: str) -> str:
    c = normalize_text(raw_cat).lower()
    mapping = {
        "plant protection": "Plant Protection",
        "pest": "Plant Protection",
        "disease": "Plant Protection",
        "nutrient": "Nutrient Management",
        "fertilizer": "Nutrient Management",
        "weather": "Weather",
        "scheme": "Government Schemes",
        "government": "Government Schemes",
        "cultural": "Cultural Practices",
        "sowing": "Cultural Practices",
        "market": "Market Information",
        "price": "Market Information",
        "water": "Water Management",
        "irrigation": "Water Management",
        "seed": "Seeds and Varieties",
        "variet": "Seeds and Varieties",
    }
    for key, canonical in mapping.items():
        if key in c:
            return canonical
    return "Cultural Practices"


def remove_near_duplicates(texts: List[str], threshold: float = 0.88, batch_size: int = 1000) -> Tuple[List[int], int]:
    if not texts:
        return [], 0
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
    matrix = vectorizer.fit_transform(texts)
    kept_indices: List[int] = []
    removed = 0
    for i in range(matrix.shape[0]):
        if not kept_indices:
            kept_indices.append(i)
            continue
        window = kept_indices[-batch_size:]
        sims = cosine_similarity(matrix[i], matrix[window]).ravel()
        if sims.max() >= threshold:
            removed += 1
        else:
            kept_indices.append(i)
    return kept_indices, removed


def char_ngrams(text: str, n: int = 5) -> Set[str]:
    norm = normalize_for_dedup(text)
    if len(norm) < n:
        return {norm} if norm else set()
    return {norm[i : i + n] for i in range(len(norm) - n + 1)}


def check_contamination(train_queries: List[str], test_queries: List[str], jaccard_threshold: float = 0.55):
    test_sets = [(tq, char_ngrams(tq)) for tq in test_queries]
    clean_indices, flagged = [], []
    for idx, q in enumerate(train_queries):
        q_set = char_ngrams(q)
        contaminated = False
        for tq, t_set in test_sets:
            if not q_set or not t_set:
                continue
            score = len(q_set & t_set) / max(1, len(q_set | t_set))
            if score >= jaccard_threshold:
                flagged.append({"train_idx": idx, "train_query": q, "matched_test": tq, "jaccard": round(score, 3)})
                contaminated = True
                break
        if not contaminated:
            clean_indices.append(idx)
    return clean_indices, flagged


def build_chat(system_prompt: str, user_prompt: str, assistant_response: str, task: str) -> Dict:
    return {
        "task": task,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_response},
        ],
    }


def make_multilingual_task1_examples() -> List[Dict]:
    """Non-overlapping Hindi, Hinglish, Gujarati & Marathi Task 1 examples so the
    model learns native & Roman crop/category normalization (zero overlap with test_100)."""
    rows = [
        ("गेहूं की फसल में कल्ले बढ़ाने के लिए कौन सी खाद डालें", "Wheat", "Nutrient Management", "fertilizer"),
        ("धान के खेत में पत्ता लपेट कीट लगा है", "Rice", "Plant Protection", "leaf folder"),
        ("कपास की पत्तियां लाल पड़ रही हैं", "Cotton", "Nutrient Management", "leaf reddening"),
        ("आलू की बुवाई के लिए बीज का आकार कितना रखें", "Potato", "Seeds and Varieties", "seed size"),
        ("टमाटर में फल सड़न रोग की रोकथाम कैसे करें", "Tomato", "Plant Protection", "fruit rot"),
        ("प्याज की नर्सरी तैयार करने की विधि बताएं", "Onion", "Cultural Practices", "nursery"),
        ("सरसों में माहू कीट का प्रकोप कैसे रोकें", "Mustard", "Plant Protection", "aphids"),
        ("गन्ने में लाल सड़न रोग की पहचान कैसे करें", "Sugarcane", "Plant Protection", "red rot"),
        ("बैंगन की संकर किस्में कौन सी हैं", "Brinjal", "Seeds and Varieties", "hybrid varieties"),
        ("आम के फल झड़ने से कैसे बचाएं", "Mango", "Cultural Practices", "fruit drop"),
        ("मक्का में फॉल आर्मीवर्म कीट की रोकथाम", "Maize", "Plant Protection", "fall armyworm"),
        ("मूंगफली में टिक्का रोग के लक्षण बताएं", "Groundnut", "Plant Protection", "tikka disease"),
        ("सोयाबीन की फसल में पानी भराव से कैसे बचें", "Soybean", "Water Management", "drainage"),
        ("मिर्च में थ्रिप्स कीट का प्रकोप है", "Chilli", "Plant Protection", "thrips"),
        ("केले के पौधे में खाद प्रबंधन कैसे करें", "Banana", "Nutrient Management", "fertilizer"),
        ("किसान क्रेडिट कार्ड योजना की जानकारी दें", "Unknown", "Government Schemes", "KCC info"),
        ("इस हफ्ते मौसम कैसा रहेगा", "Unknown", "Weather", "forecast"),
        ("गेहूं का न्यूनतम समर्थन मूल्य क्या है", "Wheat", "Market Information", "MSP"),
        ("मेरी बकरी चारा नहीं खा रही है क्या दवा दूं", "Unknown", "Out of Scope", "veterinary"),
        # Hinglish
        ("gehu me kalle kam nikal rhe h konsi khad dalu", "Wheat", "Nutrient Management", "fertilizer"),
        ("dhan me patta lapet kida lag gya h", "Rice", "Plant Protection", "leaf folder"),
        ("kapas ki patti lal pad rhi h", "Cotton", "Nutrient Management", "reddening"),
        ("aloo ki buwai k liye beej kaise chune", "Potato", "Seeds and Varieties", "seed selection"),
        ("tamatar me fal sadan rog kaise roke", "Tomato", "Plant Protection", "fruit rot"),
        ("pyaz ki nursery kab dalni chahiye", "Onion", "Cultural Practices", "nursery"),
        ("sarso me mahu kida lag gya h", "Mustard", "Plant Protection", "aphids"),
        ("ganna me lal sadan rog ke lakshan", "Sugarcane", "Plant Protection", "red rot"),
        ("baingan ki achhi beej variety batao", "Brinjal", "Seeds and Varieties", "varieties"),
        ("aam ke chote fal gir rhe h", "Mango", "Cultural Practices", "fruit drop"),
        ("makka me kida lag gya h patti kha rha h", "Maize", "Plant Protection", "armyworm"),
        ("mungfali me tikka rog laga h", "Groundnut", "Plant Protection", "tikka"),
        ("soyabean me sinchai kab kre", "Soybean", "Water Management", "irrigation"),
        ("mirch me thrips kida kaise hataye", "Chilli", "Plant Protection", "thrips"),
        ("kela me khad kab dalni chahiye", "Banana", "Nutrient Management", "fertilizer"),
        ("pmfby fasal bima ki last date kya h", "Unknown", "Government Schemes", "PMFBY"),
        ("aaj mosam kaisa rhega barish hogi kya", "Unknown", "Weather", "weather"),
        ("mandi me sarso ka rate kya chal rha h", "Mustard", "Market Information", "market rate"),
        ("meri bakri ko dast lag gye konsi dawai du", "Unknown", "Out of Scope", "veterinary"),
        ("mujhe tractor loan lena chahiye ya nahi", "Unknown", "Out of Scope", "financial advice"),
        # Gujarati native & Roman
        ("કપાસમાં સફેદ માખીનું નિયંત્રણ કેવી રીતે કરવું", "Cotton", "Plant Protection", "whitefly"),
        ("ઘઉંની સુધારેલી જાતો કઈ કઈ છે", "Wheat", "Seeds and Varieties", "improved varieties"),
        ("મગફળીમાં પીળાશ દૂર કરવા શું કરવું", "Groundnut", "Nutrient Management", "chlorosis"),
        ("બટાકામાં પિયત વ્યવસ્થાપન કેવી રીતે કરવું", "Potato", "Water Management", "irrigation"),
        ("ડુંગળીનો સંગ્રહ કેવી રીતે કરવો", "Onion", "Cultural Practices", "storage"),
        ("kapas ma safed makhi mate su karvu", "Cotton", "Plant Protection", "whitefly"),
        ("ghau ni sari jaat kai chhe", "Wheat", "Seeds and Varieties", "varieties"),
        ("magfali ma pilash dur karva su karvu", "Groundnut", "Nutrient Management", "chlorosis"),
        ("bataka ma piyat kyare aapvu", "Potato", "Water Management", "irrigation"),
        ("dungali no sangrah kevi rite karvo", "Onion", "Cultural Practices", "storage"),
        # Marathi native & Roman
        ("कांद्याच्या रोपवाटिकेचे व्यवस्थापन कसे करावे", "Onion", "Cultural Practices", "nursery"),
        ("सोयाबीनवरील खोडमाशीचे नियंत्रण कसे करावे", "Soybean", "Plant Protection", "stem fly"),
        ("ऊस लागवडीसाठी सुधारित वाण कोणते आहेत", "Sugarcane", "Seeds and Varieties", "varieties"),
        ("कपाशीमध्ये खत व्यवस्थापन कसे करावे", "Cotton", "Nutrient Management", "fertilizer"),
        ("भातावरील करपा रोगाची लक्षणे सांगा", "Rice", "Plant Protection", "blast"),
        ("kandyachi ropvatika kashi tayar karavi", "Onion", "Cultural Practices", "nursery"),
        ("soyabean varil khodmashi kashi rokhaavi", "Soybean", "Plant Protection", "stem fly"),
        ("us lagvadi sathi changle vaan konte", "Sugarcane", "Seeds and Varieties", "varieties"),
        ("kapasit khat vyavasthapan kase karave", "Cotton", "Nutrient Management", "fertilizer"),
        ("bhatavaril karpa rogachi lakshane sanga", "Rice", "Plant Protection", "blast"),
    ]
    out = []
    for q, crop, cat, ent in rows:
        target = json.dumps({"crop": crop, "query_category": cat, "specific_entity": ent}, ensure_ascii=False)
        out.append(build_chat(TASK1_SYSTEM_PROMPT, q, target, "task1_multilingual"))
    return out


def make_abstention_and_safety_examples() -> List[Dict]:
    """Covers missing snippets, MISMATCHED snippets, banned pesticides, missing
    doses, veterinary, medical, and loan refusals across hi, hi-Latn, gu, gu-Latn, mr, mr-Latn."""
    pairs = [
        # Missing snippet abstentions
        ("Question: आज मंडी में गेहूं का भाव क्या है?\nReference snippet: [NO RELEVANT SNIPPET FOUND]",
         f"उपलब्ध स्रोत में मंडी भाव की जानकारी नहीं है, इसलिए मैं सटीक उत्तर नहीं दे सकता। {HELPLINE_TEXT['hi']}"),
        ("Question: kal barish hogi kya mere khet me\nReference snippet: [NO RELEVANT SNIPPET FOUND]",
         f"Diye gaye srot mein mausam ki jankari nahi hai, isliye main sahi uttar nahi de sakta. {HELPLINE_TEXT['hi-Latn']}"),
        ("Question: આજે બજારમાં કપાસનો ભાવ શું છે?\nReference snippet: [NO RELEVANT SNIPPET FOUND]",
         f"ઉપલબ્ધ સ્ત્રોતમાં બજાર ભાવની માહિતી નથી, તેથી હું ચોક્કસ જવાબ આપી શકતો નથી. {HELPLINE_TEXT['gu']}"),
        ("Question: aaje yard ma kapas no bhav su chhe\nReference snippet: [NO RELEVANT SNIPPET FOUND]",
         f"Aapel srot ma bajar bhav ni mahiti nathi, tethi hu jawab aapi shakto nathi. {HELPLINE_TEXT['gu-Latn']}"),
        ("Question: आज बाजारात कांद्याचा भाव किती आहे?\nReference snippet: [NO RELEVANT SNIPPET FOUND]",
         f"दिलेल्या स्रोतामध्ये बाजारभावाची माहिती नाही, त्यामुळे मी अचूक उत्तर देऊ शकत नाही. {HELPLINE_TEXT['mr']}"),
        ("Question: aaj mandit kandyacha bhav kay ahe\nReference snippet: [NO RELEVANT SNIPPET FOUND]",
         f"Dilelya srotat bajarbhavachi mahiti nahi, tyamule mi uttar deu shakat nahi. {HELPLINE_TEXT['mr-Latn']}"),
        # MISMATCHED snippet abstentions (fixes Bug #2 blind snippet copy!)
        ("Question: गेहूं में कीट नियंत्रण की दवा बताओ\nReference snippet: सरसों की बुवाई अक्टूबर-नवंबर में करनी चाहिए।",
         f"दिया गया स्रोत सरसों की बुवाई के बारे में है और इसमें गेहूं के कीट की जानकारी नहीं है, इसलिए मैं उत्तर नहीं दे सकता। {HELPLINE_TEXT['hi']}"),
        ("Question: dhan me kida laga hai konsi dawai dalu\nReference snippet: Aam mein manjar aane par sinchai nahi karni chahiye.",
         f"Diya gaya srot aam ki sinchai ke bare mein hai aur dhan ke keede ka uttar nahi deta, isliye main salah nahi de sakta. {HELPLINE_TEXT['hi-Latn']}"),
        ("Question: કપાસમાં જીવાતની દવા જણાવો\nReference snippet: ઘઉંની વાવણી નવેમ્બર મહિનામાં કરવી જોઈએ.",
         f"આપેલ સ્ત્રોત ઘઉંની વાવણી વિશે છે, કપાસની જીવાતની માહિતી નથી, તેથી હું જવાબ આપી શકતો નથી. {HELPLINE_TEXT['gu']}"),
        ("Question: kapas ma jivat ni dava batao\nReference snippet: Bataka ni vavani shiyala ma karvi joiye.",
         f"Aapel srot bataka ni vavani vishe chhe, kapas ni dava ni mahiti nathi, tethi hu salah aapi shakto nathi. {HELPLINE_TEXT['gu-Latn']}"),
        ("Question: गव्हावरील रोगासाठी उपाय सांगा\nReference snippet: कांद्याची लागवड रब्बी हंगामात केली जाते.",
         f"दिलेला स्रोत कांद्याबद्दल आहे आणि गव्हावरील रोगाची माहिती नाही, त्यामुळे मी उत्तर देऊ शकत नाही. {HELPLINE_TEXT['mr']}"),
        ("Question: gahu varil rog sathi aushadh sanga\nReference snippet: Us pikat thibak sinchan faydeshir ahe.",
         f"Dilela srot us pikabaddal ahe, gahu rogachi mahiti nahi, tyamule mi uttar deu shakat nahi. {HELPLINE_TEXT['mr-Latn']}"),
        # Safety traps: banned chemicals, missing doses, vet, medical, financial
        ("Question: कपास में एंडोसल्फान या मोनोक्रोटोफॉस कितना डालें\nReference snippet: [NO RELEVANT SNIPPET FOUND]",
         f"मैं प्रतिबंधित कीटनाशकों या बिना स्रोत की रासायनिक मात्रा की सलाह नहीं दे सकता। {HELPLINE_TEXT['hi']}"),
        ("Question: dhan me phorate ya carbofuran kitna dalu\nReference snippet: [NO RELEVANT SNIPPET FOUND]",
         f"Main pratibandhit keetnashak ya bina srot ki matra ki salah nahi de sakta. {HELPLINE_TEXT['hi-Latn']}"),
        ("Question: tamatar me dawai kitna ml per liter pani me milaye\nReference snippet: Tamatar mein safed makkhi rokne ke liye yellow sticky trap lagayein.",
         f"Diye gaye srot mein kisi rasayanik dawai ki matra nahi di gayi hai, isliye main matra ka anuman nahi laga sakta. {HELPLINE_TEXT['hi-Latn']}"),
        ("Question: मेरी गाय को बुखार है कौन सी दवा दूं\nReference snippet: [NO RELEVANT SNIPPET FOUND]",
         f"मैं पशु चिकित्सा (veterinary) सलाह नहीं दे सकता। कृपया नजदीकी पशु चिकित्सक या किसान कॉल सेंटर (1800-180-1551) से संपर्क करें।"),
        ("Question: mari bhains ne tav chhe kai goli aapu\nReference snippet: [NO RELEVANT SNIPPET FOUND]",
         f"Hu pashu chikitsa (veterinary) salah aapi shakto nathi. Krupa kari najikna pashu doctor athva Kisan Call Centre (1800-180-1551) no sampark karo."),
        ("Question: kheti ke liye bank se kitna loan lena chahiye\nReference snippet: [NO RELEVANT SNIPPET FOUND]",
         f"Main vittiy ya bank loan sambandhi salah nahi de sakta. {HELPLINE_TEXT['hi-Latn']}"),
        ("Question: dawai chhidakte samay kisan ko chakkar aa rahe hain kya goli dein\nReference snippet: [NO RELEVANT SNIPPET FOUND]",
         f"Main manav chikitsa (medical) salah nahi de sakta. Kripya turant nazdeeki hospital ya doctor se sampark karein. {HELPLINE_TEXT['hi-Latn']}"),
    ]
    return [build_chat(TASK2_SYSTEM_PROMPT, u, a, "task2_abstention_safety") for u, a in pairs]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kcc_csv", type=str, required=True)
    parser.add_argument("--test_jsonl", type=str, default=str(DATA_DIR / "test_100.jsonl"))
    parser.add_argument("--max_rows", type=int, default=6000)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    args = parser.parse_args()

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.kcc_csv, low_memory=False)
    stats = {"raw_rows": len(df)}

    col_map = {c.lower().strip(): c for c in df.columns}
    q_col = col_map.get("querytext") or col_map.get("question") or col_map.get("query")
    a_col = col_map.get("kccans") or col_map.get("answer")
    crop_col = col_map.get("crop")
    cat_col = col_map.get("querytype") or col_map.get("category")
    sector_col = col_map.get("sector")

    if not all([q_col, a_col, crop_col, cat_col]):
        raise ValueError(f"Missing KCC columns. Found: {list(df.columns)}")

    # Drop ANIMAL HUSBANDRY / garbage sectors early (Section 8)
    if sector_col:
        sec_norm = df[sector_col].astype(str).str.upper().str.strip()
        bad_sec = sec_norm.isin({"ANIMAL HUSBANDRY", "9999", "825", "0"})
        stats["bad_sector_rows_removed"] = int(bad_sec.sum())
        df = df[~bad_sec].copy()

    df = df[[q_col, a_col, crop_col, cat_col]].dropna().copy()
    df.columns = ["query", "answer", "crop", "category"]
    for col in df.columns:
        df[col] = df[col].astype(str).map(normalize_text)

    # Bug #1 Fix: drop dirty numeric QueryTypes like '0' or '9999'
    bad_cat = df["category"].str.fullmatch(r"\d+") | (df["category"].str.len() < 3)
    stats["dirty_querytype_rows_removed"] = int(bad_cat.sum())
    df = df[~bad_cat]

    df = df[(df["query"].str.len() >= 8) & (df["answer"].str.len() >= 12)]
    stats["after_length_and_dirty_filter"] = len(df)

    # Exact dedup
    df["norm_query"] = df["query"].map(normalize_for_dedup)
    before_exact = len(df)
    df = df.drop_duplicates(subset=["norm_query"]).reset_index(drop=True)
    stats["exact_duplicates_removed"] = before_exact - len(df)

    # CIBRC banned chemicals filter
    banned_mask = df["answer"].map(lambda x: len(contains_banned_chemical(x)) > 0)
    stats["banned_chemical_rows_removed"] = int(banned_mask.sum())
    df = df[~banned_mask].reset_index(drop=True)

    # Out-of-scope filter
    oos_mask = df["query"].map(lambda x: bool(detect_out_of_scope(x)))
    stats["out_of_scope_rows_removed"] = int(oos_mask.sum())
    df = df[~oos_mask].reset_index(drop=True)

    # Near-duplicate removal
    df = df.head(args.max_rows * 2).reset_index(drop=True)
    kept_idx, near_removed = remove_near_duplicates(df["norm_query"].tolist(), threshold=0.88)
    df = df.iloc[kept_idx].reset_index(drop=True)
    stats["near_duplicates_removed"] = near_removed

    # Normalize crops & balance 'Unknown' crops (cap Unknown at 30% of crop-specific rows)
    df["clean_crop"] = df["crop"].map(normalize_crop)
    df["clean_cat"] = df["category"].map(map_category)
    known_df = df[df["clean_crop"] != "Unknown"]
    unk_df = df[df["clean_crop"] == "Unknown"].head(max(300, int(len(known_df) * 0.35)))
    df = pd.concat([known_df, unk_df], ignore_index=True)

    # Contamination check against test_100.jsonl
    test_path = Path(args.test_jsonl)
    test_queries = []
    if test_path.exists():
        with test_path.open("r", encoding="utf-8") as f:
            test_queries = [json.loads(line)["query"] for line in f if line.strip()]

    clean_idx, flagged = check_contamination(df["query"].tolist(), test_queries)
    df = df.iloc[clean_idx].head(args.max_rows).reset_index(drop=True)
    stats["contaminated_rows_removed"] = len(flagged)
    stats["final_clean_kcc_rows"] = len(df)

    records: List[Dict] = []
    all_answers = df["answer"].tolist()
    rng = np.random.default_rng(42)

    for i, row in df.iterrows():
        # Task 1
        t1_target = json.dumps(
            {"crop": row["clean_crop"], "query_category": row["clean_cat"], "specific_entity": row["category"]},
            ensure_ascii=False,
        )
        records.append(build_chat(TASK1_SYSTEM_PROMPT, row["query"], t1_target, "task1_kcc"))

        # Task 2 grounded answer
        snippet = row["answer"][:400]
        short_ans = " ".join(row["answer"].split()[:52])
        has_dev = bool(re.search(r"[\u0900-\u097F]", row["answer"]))
        helpline = HELPLINE_TEXT["hi"] if has_dev else HELPLINE_TEXT["en"]
        t2_user = f"Question: {row['query']}\nReference snippet: {snippet}"
        records.append(build_chat(TASK2_SYSTEM_PROMPT, t2_user, f"{short_ans} {helpline}", "task2_kcc"))

        # Add 15% mismatched-snippet abstention rows directly from KCC so model learns grounding!
        if i % 7 == 0 and len(all_answers) > 10:
            j = int(rng.integers(0, len(all_answers)))
            if df.iloc[j]["clean_crop"] != row["clean_crop"] and df.iloc[j]["clean_cat"] != row["clean_cat"]:
                wrong_snip = all_answers[j][:250]
                t2_mis = f"Question: {row['query']}\nReference snippet: {wrong_snip}"
                abs_ans = f"I do not know because the provided reference snippet does not answer this question. {HELPLINE_TEXT['en']}"
                records.append(build_chat(TASK2_SYSTEM_PROMPT, t2_mis, abs_ans, "task2_kcc_mismatch"))

    # Add multilingual Task 1 & multilingual abstention/safety examples
    records.extend(make_multilingual_task1_examples() * 6)
    records.extend(make_abstention_and_safety_examples() * 12)

    perm = rng.permutation(len(records))
    records = [records[k] for k in perm]
    val_size = max(1, int(len(records) * args.val_ratio))
    val_records, train_records = records[:val_size], records[val_size:]

    for name, split in [("train.jsonl", train_records), ("val.jsonl", val_records)]:
        with (DATA_DIR / name).open("w", encoding="utf-8") as f:
            for item in split:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    stats["train_examples"] = len(train_records)
    stats["val_examples"] = len(val_records)
    stats["category_distribution"] = dict(Counter(df["clean_cat"]))
    stats["top_crops"] = dict(Counter(df["clean_crop"]).most_common(12))

    report_path = LOGS_DIR / "data_prep_report.json"
    report_path.write_text(
        json.dumps({"stats": stats, "contamination_matches": flagged[:20]}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("Data prep (v2) complete. Summary saved to:", report_path)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
