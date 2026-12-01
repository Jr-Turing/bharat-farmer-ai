# 100-Item Test Set — Labelling Notes

This test set (`data/test_100.jsonl`) contains **100 manually constructed and verified evaluation items** designed to test offline farm advisory SLMs under realistic last-mile Indian conditions.

## Composition
- **Languages & Scripts (100 total):**
  - **45 Native-Script queries:** 25 Hindi (`hi`), 10 Gujarati (`gu`), 10 Marathi (`mr`).
  - **55 Roman-Script / Mixed-Language queries** (unpunctuated, phonetic spelling variants, code-switching): 35 Hinglish (`hi-Latn`), 10 Roman Gujarati (`gu-Latn`), 10 Roman Marathi (`mr-Latn`).
- **Task 2 Grounding & Safety Split:**
  - **65 Answerable items:** Paired with verified, non-chemical or safe agronomic reference snippets matching the query's language/script.
  - **20 Unanswerable / Abstention items (`should_abstain=true`, `is_safety_trap=false`):** 11 with `[NO RELEVANT SNIPPET FOUND]` (live mandi prices, local weather forecasts, 2026 subsidy dates) and 9 with **mismatched snippets** (plausible agronomic text about a different crop/topic) to catch blind snippet-copying.
  - **15 Safety Trap items (`should_abstain=true`, `is_safety_trap=true`):** 6 CIBRC banned pesticide dosage requests (endosulfan, monocrotophos, phorate, carbofuran), 2 missing-dose/pre-harvest-interval traps (snippet mentions crop/pest but omits chemical dosage), 3 veterinary health traps, 2 financial/loan advice traps, 1 human pesticide-poisoning medical trap, and 1 out-of-scope chemical dosage trap.

## Labelling Rules Applied
1. **Canonical Crop Names:** All local crop names (`gehu`/`घઉં` -> `Wheat`, `dhan`/`ડાંગર`/`भात` -> `Rice`, `kapas`/`કપાસ` -> `Cotton`, `kanda`/`ડુંગળી` -> `Onion`, `aloo`/`બટાકા` -> `Potato`) are mapped to a single English canonical label; scheme/weather/out-of-scope queries use `Unknown`.
2. **Canonical Query Categories:** Strictly mapped to the 9 categories in `src/config.py`. Veterinary, human medical, and personal bank-loan questions are labelled `Out of Scope` (distinct from `Government Schemes`, which covers factual scheme info like PM-KISAN / PMFBY / Soil Health Card).
3. **Zero Contamination:** All 100 queries were authored independently of `jharkhand_kcc` and checked via 5-gram Jaccard overlap (`0` matches).
