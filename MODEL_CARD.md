# Model card: bharat-farmer-ai (one page)

**Base model:** Qwen2.5-1.5B-Instruct (1.5B params) + LoRA/QLoRA adapters (Task 1, Task 2). Quantised: GGUF Q4_K_M.
**Intended use:** offline help for parsing farmer queries and answering ONLY from a supplied source snippet, in hi/gu/mr.
**Not for:** pesticide/fertiliser doses not in the source, veterinary, human-medical or financial advice, any use without human help access.

## Training data
KCC records (n=__ after cleaning from __ raw; __ exact + __ near-duplicates removed), splits, augmentation (Roman transliteration, typos), teacher (if any): ____. Licences: see DATA_SOURCES.md.

## Measured results (test set n=100, own labels)
| System | Crop acc | Category macro-F1 | Native F1 | Roman F1 | Groundedness | **Abstention** |
|---|---|---|---|---|---|---|
| No-model baseline | | | | | | |
| Base 1.5B (no training) | | | | | | |
| Qwen2.5-7B-Instruct (no training) | | | | | | |
| Fine-tuned fp16 | | | | | | |
| Fine-tuned Q4_K_M | | | | | | |

Per language (hi / gu / mr) in report. Memory: __ GB GPU; CPU: __ tok/s on <machine>; first token __ s; size on disk __ MB.

## Known failure modes
(The ones you could NOT fix. Be specific, with examples.)

## Limitations
Language label is approximated from script/state; groundedness metric is an automatic proxy; test set is small (n=100, wide confidence intervals).
