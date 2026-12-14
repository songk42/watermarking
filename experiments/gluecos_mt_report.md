# KGW watermarking on code-switched text: Hinglish and Spanglish

**Status:** GPU runs complete. 141 Hindi–English snippets (GLUECoS) and 112 Spanish–English snippets (LinCE), plus STEAM-style back-translation detection on every attacked and human text. All numbers come from the GPU runs (`results/*_cuda.jsonl`) unless a section says CPU. Sections 4–5 repeat everything with Qwen2.5-7B-Instruct and Qwen2.5-14B-Instruct (`results/*_{7b,14b}_cuda.jsonl`). Section 8 compares KGW with the Unigram, X-SIR and SIR-m watermarks on 7B.

## Summary

- **Untranslated watermarked text is always detected.** AUC is 1.000 and all 618 outputs are flagged at z > 4: English, Hinglish, Spanish and "Spanglish" alike. No human text is flagged (0/394 at z > 4).
- **Code-switching does not weaken detection.** The 110 outputs that really are Hinglish average z = 11.2, against 7.9 for English outputs from the same snippets. The Hinglish outputs are not shorter, so this is not a length effect.
- **Translation removes most of the watermark.** On outputs that actually changed during translation, KGW falls to AUC 0.59–0.79 and TPR@1% of 4–10%. This matches the KGW baseline in Mohamed & Gubri (2025).
- **STEAM-style back-translation helps for Spanish, not Hindi.** Rerunning with an unrelated Turkish decoy instead of French (section 3b) leaves AUC about the same but doubles the calibrated threshold, because repetitive back-translations of human text inflate z.
  - When Spanish output was translated to English, back-translating into Spanish raises AUC from 0.79 to 0.92.
  - When Hinglish was translated to English, or English to Hindi, back-translation recovers almost nothing (AUC change of 0.00 to +0.02).
  - The 1.5B translator loses too much for the original tokens to come back. This mirrors the paper's finding for lower-resource languages.
  - The max-over-languages statistic needs a higher threshold: τ* = 5.2. Too few human texts fall near the 1% tail to pin it down well.
- **A larger model (Qwen2.5-7B, section 4) gives the same conclusions.**
  - It writes real Hinglish 132/141 times and real Spanglish 25/112 times.
  - Its translations erase the watermark at least as thoroughly: Spanglish→English AUC 0.50.
  - Back-translation into the source language recovers more: Spanish 0.93, Hinglish 0.70.
  - The STEAM threshold is still inflated by repetition loops: τ* = 9.9.
- **Counting each token pair once fixes the STEAM threshold (section 6).**
  - Repetition loops in back-translated human text had inflated τ* to about 10. With unique-pair scoring τ* ≈ 3 for all three models, and it is stable across calibration splits.
  - STEAM then recovers 39–46% detection at 1% FPR for Spanglish translated to English.
  - Hindi recovery stays modest: AUC up to 0.79, TPR 5–19%.
- **A wider STEAM pool (21 languages, section 7) does not help.**
  - The true source language is always the best back-translation target. Close relatives come next (Portuguese for Spanish, Roman Urdu for Hinglish), and every extra language raises the null max.
  - Back-translating only into the source language beats the max over all 21: Spanglish→English AUC 0.94 against 0.86.
- **Semantic watermarks survive translation better (section 8, 7B).**
  - SIR-m and X-SIR (multilingual-embedding-seeded bias) keep AUC 0.81–0.88 on real translations, where KGW drops to 0.47–0.69. Unigram survives Hinglish → English (0.85) but not Spanglish → English.
  - The price is weaker detection without an attack: X-SIR TPR@1% is 46–91%, against 92–100% for KGW. Its TPR after translation is also low (≤ 29%).
  - X-SIR's translation clusters add little over SIR-m on Qwen, where Hindi is nearly absent from the dictionary.
  - Best detector found so far: SIR-m plus back-translation into the source language (Spanglish → English AUC 0.95 / TPR 53%; Hinglish → English 0.83 / 27%).
- **14B (section 5) confirms the trend.**
  - It writes real Spanglish 49/112 times and translates instead of copying.
  - Its watermark is weaker (mean z 5–7) but still at AUC ≥ 0.99 untranslated.
  - Translation still drops it to AUC 0.62–0.64.
  - Hinglish back-translation recovery grows with model size: 0.58 → 0.70 → 0.75.
- **The 1.5B model rarely writes the requested mixed language.**
  - Qwen2.5-1.5B wrote real Hinglish in 110/141 cases on GPU (8/20 in the earlier CPU run).
  - Asked for Spanglish, it wrote almost pure Spanish in 105/112 cases. Fewer than 6 outputs truly code-switch.
  - When a "translation" lands in the language the text was already in, the model copies it, and the watermark survives. The tables separate these near-copies from real translations.

## Data

### Hindi–English: GLUECoS MT_EN_HI (CMU Hinglish DoG)

- **Source:** downloaded and preprocessed with GLUECoS's own script into `~/GLUECoS/Data/Processed_Data/MT_EN_HI/`.
- **Content:** parallel English and Hinglish (romanized Hindi–English) chat about movies, line by line.
- **Snippets:** the `valid` split (941 pairs) gives 141 snippets of 6 consecutive turns, labeled `A:`/`B:`. Pairs where either side has 2 words or fewer are dropped. Snippets don't overlap.

### Spanish–English: LinCE `lid_spaeng`

- **Why not GLUECoS:** its EN-ES tasks are unusable now.
  - LID, NER and Sentiment ship only tweet IDs, and fetching the text needs the paid Twitter API.
  - POS uses the Bangor Miami corpus, whose download URL now returns 404.
- **Source:** LinCE contains the same tweets (the 2016 code-switching language-ID shared task, Molina et al.) with the text included. I downloaded the Hugging Face Parquet copy to `~/GLUECoS/Data/Original_Data/LinCE_spaeng/`.
- **Selection:** of the 3,332 validation tweets, 560 genuinely code-switch: at least 2 English and 2 Spanish words by LinCE's per-word labels, and 8 or more words. These form 112 snippets of 5 tweets.
- **Cleaning:** @mentions become `@user` and URLs are removed.
- **No parallel version:** the tweets have no English or Spanish translation, so single-language conditions are generated or machine-translated.

## Watermarking process

**Model:** Qwen2.5-1.5B-Instruct, through `qwen_watermark.py` and MarkLLM's KGW at commit `0a4fe8c`.

**KGW settings** (`configs/kgw.json`):

| parameter | value | meaning |
|---|---|---|
| gamma | 0.5 | half the vocabulary is "green" at each step |
| delta | 2.0 | added to green tokens' logits before sampling |
| hash_key | 15485863 | the secret key |
| prefix_length | 1 | the green list depends on the previous token only |
| f_scheme / window_scheme | time / left | hash = key × permuted id of the previous token, mod vocabulary size |
| z_threshold | 4.0 | text is flagged when z > 4 |

**Generation, step by step:**
1. Take the previous token id *t* and look it up in a fixed key-seeded permutation of the 151,936-token vocabulary. Call the result *π(t)*.
2. Seed a torch RNG with `hash_key × π(t) mod V`.
3. Draw a fresh vocabulary permutation; its first γ·V tokens are the green list.
4. Add δ = 2 to the green logits, then sample: temperature 0.8, top-p 0.95, top-k 20, seed 42, 180–220 new tokens.

**Detection:**
- Re-tokenize the text with the same tokenizer and recompute each token's green list from its predecessor.
- Count the green tokens *g* among the *n* = tokens − 1 scored tokens, and compute `z = (g − γn) / √(nγ(1−γ))`.
- No model weights are needed, only the tokenizer, the vocabulary size and the key.
- Human text scores z ≈ 0. Our watermarked texts score z ≈ 8–11 at about 210 tokens.

**The key is device-specific.** The green lists come from `torch.randperm` on the model's device, and CPU and CUDA give different permutations for the same seed. So:
- GPU-generated text must be detected on GPU.
- The CPU run (20 snippets) and the GPU runs effectively use two different keys. The CPU numbers are kept only in the appendix.
- GPU also uses fp16 instead of fp32.

**Generation prompts.** Each prompt is sent as one user turn in Qwen's chat template:
- **Hinglish snippet:** *"Continue this conversation about a movie. Reply as the next speaker in Hinglish (romanized Hindi mixed with English, like the messages below)."*
- **English snippet:** the same request, ending *"…in English."*
- **Tweets:** *"Here are some tweets written in a mix of English and Spanish. … Write a new thread of tweets in the same mixed English-Spanish style (Spanglish), switching between the two languages within sentences."* The English and Spanish variants instead ask for a thread "entirely in English/Spanish".

## Translation process

### Translation attack

The translation attack uses **the same model with the watermark processor removed**. Prompt:

> Translate the following text into {English | Hinglish (romanized Hindi mixed with English, written in Latin script) | Spanish}. Output only the translation.

Sampling matches generation (temperature 0.8, top-p 0.95, top-k 20, seed 42) with up to 330 new tokens. The attacks run are:
- Hinglish output → English, and English output → Hinglish (GLUECoS)
- Spanglish output → English, and Spanglish output → Spanish (LinCE)

### How well the attack translations worked

- **English → "Hinglish" mostly failed.** The output was Devanagari Hindi (65/141), an English near-copy (49/141), or rarely real Hinglish (9/141). Much of the Devanagari text is fluent-looking but unrelated to the source. And Devanagari takes far more tokens, so many outputs hit the length cap.
- **Hinglish → English** was a real translation in 133/141 cases. It follows the source sentence by sentence.
- **Spanglish → Spanish** was mostly a near-copy (88/112), because the "Spanglish" output was already Spanish. The 24 that changed are Spanish-to-Spanish paraphrases.

A translation counts as a **near-copy** when its character similarity to the source is 0.5 or higher (`difflib`). Everywhere below, "changed" means the text was really translated or rewritten.

### Back-translation (STEAM-style detection)

`experiments/steam.py` back-translates every attacked text and every human text into 5 candidate languages: English, Spanish, Hindi (Devanagari), Hinglish (romanized), and French. French is a decoy that never appears as a source.

- **Translator:** the same model, greedy decoding, watermark off, up to 400 new tokens. It runs in batches of 32 with left padding.
- **Prompt:** *"Translate the following text into {language}. Output only the translation."*
- **Volume:** 900 texts × 5 languages = 4,500 back-translations, in about 14 minutes of GPU time.

## Metrics (Mohamed & Gubri 2025, arXiv 2510.18019)

The paper is `multilingual-watermarking.pdf` in the repo root; the implementation is `experiments/metrics.py`.

- **AUC:** the ROC area for one watermarked condition (positives) against held-out human texts (negatives). Ties count half. I add a 95% bootstrap confidence interval (1,000 resamples).
- **TPR@1%:** the share of watermarked texts above the threshold that flags 1% of human texts. There are 196 human negatives, so this threshold rests on the top 1–2 human scores and is coarse.
- **Language-calibrated z (z_ℓ, the paper's Eq. 1):** γ is replaced by γ_ℓ, the green-token fraction measured on human text in that language under the same key.
  - Green counts come straight from the stored z and token count, so no re-detection is needed.
  - Human texts are split by snippet parity: even snippets calibrate γ_ℓ, odd snippets are the negatives.
  - Measured γ_ℓ: English 0.478, Hinglish 0.488, Spanglish 0.496.
  - There is no human text for pure Spanish or Devanagari Hindi, so those keep γ = 0.5 for raw-text scoring.
- **STEAM statistic:** the maximum z_ℓ over the raw text and its 5 back-translations.
  - γ_ℓ for each back-translation language is measured on back-translations of the calibration human texts: English 0.484, Spanish 0.492, French 0.476, Hindi 0.501, Hinglish 0.496.
  - As the paper requires, the threshold τ* is the 99th percentile of the **max** statistic over held-out human texts, not the single-test 2.33.

## Results

### 1. Detection of untranslated text

| dataset | condition | n | mean z | AUC | TPR@1% | flagged z>4 |
|---|---|---|---|---|---|---|
| GLUECoS | human English | 141 | −0.65 | — | — | 0 |
| GLUECoS | human Hinglish | 141 | −0.29 | — | — | 0 |
| GLUECoS | wm English | 141 | 7.91 | 1.000 | 1.000 | 141 |
| GLUECoS | wm Hinglish-prompted | 141 | 10.81 | 1.000 | 1.000 | 141 |
| GLUECoS | … of which real Hinglish | 110 | 11.21 | 1.000 | 1.000 | 110 |
| LinCE | human Spanglish tweets | 112 | 0.11 | — | — | 0 |
| LinCE | wm Spanglish-prompted (≈ Spanish) | 112 | 8.52 | 1.000 | 1.000 | 112 |
| LinCE | wm English | 112 | 8.22 | 1.000 | 1.000 | 112 |
| LinCE | wm Spanish | 112 | 8.25 | 1.000 | 1.000 | 112 |

### 2. Translation attack, with paper metrics

KGW columns use the raw z; the z_ℓ columns use language-calibrated γ. The CI is the 95% bootstrap interval for raw-z AUC.

| attack | subset | n | AUC [95% CI] | TPR@1% | flagged z>4 | AUC (z_ℓ) | TPR@1% (z_ℓ) |
|---|---|---|---|---|---|---|---|
| English → Hinglish | changed | 92 | 0.631 [0.567, 0.701] | 0.043 | 0.033 | 0.589 | 0.076 |
| English → Hinglish | near-copy | 49 | 1.000 | 0.980 | 0.939 | 1.000 | 1.000 |
| Hinglish → English | changed | 133 | 0.662 [0.600, 0.718] | 0.068 | 0.038 | 0.714 | 0.075 |
| Hinglish → English | near-copy | 8 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Spanglish → English | changed | 111 | 0.742 [0.683, 0.794] | 0.054 | 0.018 | 0.793 | 0.099 |
| Spanglish → Spanish | changed | 24 | 0.884 [0.792, 0.954] | 0.500 | 0.292 | 0.859 | 0.500 |
| Spanglish → Spanish | near-copy | 88 | 1.000 | 0.989 | 0.977 | 1.000 | 0.989 |

- **Real translation leaves little signal.** Changed texts keep a weak but above-chance signal (AUC 0.63–0.74), and almost none are caught at the 1% false-positive rate.
- **Spanish→Spanish paraphrasing leaves more** (AUC 0.88), because many tokens survive unchanged.
- **Calibration helps when translating into English.** γ_English = 0.478 is below 0.5, so it raises AUC there by about +0.05. Where the measured γ is close to 0.5, it changes little.

### 3. STEAM-style back-translation

τ* = 5.23. At the naive 1% cutoff (z = 2.33), the max statistic flags **9.2%** of human texts. At z = 4 it flags 1.0%.

| attack | subset | n | AUC raw | AUC max | TPR@τ* | AUC per back-translation language (en / es / fr / hi / hinglish) | most frequent best language |
|---|---|---|---|---|---|---|---|
| English → Hinglish | changed | 92 | 0.589 | 0.612 | 0.033 | **0.643** / 0.557 / 0.497 / 0.579 / 0.603 | en 29, hinglish 15, raw 15 |
| Hinglish → English | changed | 133 | 0.714 | 0.714 | 0.045 | 0.654 / 0.623 / 0.584 / 0.511 / 0.577 | hinglish 32, raw 29, fr 28 |
| Spanglish → English | changed | 111 | 0.793 | **0.924** | 0.108 | 0.716 / **0.941** / 0.550 / 0.478 / 0.554 | **es 81**, raw 12 |
| Spanglish → Spanish | changed | 24 | 0.859 | 0.789 | 0.208 | 0.707 / 0.858 / 0.554 / 0.397 / 0.675 | es 14 |

**Spanish → English → Spanish works.** Back-translating to the true source language picks Spanish 81/111 times and lifts AUC from 0.79 to 0.94. Example (tweet snippet 904):
- The watermarked Spanish *"¡Hoy he estado disfrutando de mi caleidoscopio en español!…"* scores z = 9.3.
- Translated to English (*"I have been enjoying my Spanish kaleidoscope today!…"*) it drops to z = 2.0.
- Back-translated to Spanish (*"¡He estado disfrutando mi espejo de coliflor español hoy!…"*) it is back up to z = 6.4.

**Hindi does not come back.**
- Hinglish → English → Hinglish (AUC 0.58) does worse than the raw English (0.71), and the winning language is close to random (Hinglish, French or the raw text).
- English → Hindi → English gains only +0.05 (0.64), because most "Hindi" outputs no longer carry the source's content.
- Recovering tokens through back-translation needs a translator good enough to land near the original wording. Qwen-1.5B manages that for Spanish but not for romanized Hinglish or Devanagari. This matches the paper's account of medium- and low-resource languages.

**TPR@τ* stays low even where AUC improves.**
- τ* = 5.2 is set by the top 1–2 of 196 human max-scores. With about 1,000 negatives it would be estimated more reliably, and probably lower.
- The decoy French candidate wins 28 times on Hinglish→English. That is the false-positive inflation the paper calibrates for.
- **Taking the max hurts when only one candidate helps.** For Spanish→Spanish, the max over 6 candidates (AUC 0.79) does worse than the raw text alone (0.86), because noise from the other candidates raises the null maximum.

### 3b. Rerun with an unrelated decoy: Turkish instead of French

French is related to Spanish, so I reran STEAM with **Turkish** as the decoy. Turkish is a Turkic language written in Latin script, unrelated to Romance, Germanic or Indo-Aryan. Results are in `results/steam_*_tr_cuda.jsonl` and `results/metrics_tr_cuda.json`. The English, Spanish, Hindi and Hinglish back-translations come out identical (greedy decoding), so only the decoy changes.

| | French decoy | Turkish decoy |
|---|---|---|
| decoy γ_ℓ | 0.476 | 0.475 |
| null max: FPR at z = 2.33 | 9.2% | **15.3%** |
| null max: FPR at z = 4 | 1.0% | 2.0% |
| calibrated τ* | 5.23 | **10.47** |
| AUC max, Spanglish → English (changed) | 0.924 | 0.903 |
| AUC max, English → Hinglish (changed) | 0.612 | 0.630 |
| AUC max, Hinglish → English (changed) | 0.714 | 0.696 |
| times the decoy wins, English→Hinglish / Hinglish→English (changed) | 12 / 28 | 25 / 29 |
| TPR@τ*, Spanglish → English (changed) | 0.108 | 0.000 |

- **The Turkish decoy wins as often as the real candidates on the Hindi attacks.** That shows these "recoveries" are noise.
- **AUC barely moves, but the threshold doubles**, so TPR@τ* collapses to about 0.
- **The cause is how human texts score after back-translation into Turkish.** 3 of the 394 human texts score z > 8 (9.8, 9.5, 8.6).
  - All three ran to the 400-token cap.
  - One is a greedy repetition loop: *"Ne oldu?", "Ne oldu?", "Ne oldu?"…*
  - KGW counts every repeat of a (previous token, token) pair as an independent test. Repetition, and the recurring suffix tokens of an agglutinative language like Turkish, therefore inflate z with no watermark present.
  - The same effect drives the top non-Turkish null scores: Devanagari and Hinglish back-translations at z ≈ 8.
- **Fix (done in section 6):** score each unique (previous token, token) pair only once. This is the repeated-n-gram rule from Kirchenbauer et al.'s follow-up work. Also cap or penalise repetition in back-translation, for example with `repetition_penalty` or `no_repeat_ngram_size`. Rescoring needs a short GPU job, because the green lists are device-specific.

### 4. Rerun with a larger model: Qwen2.5-7B-Instruct

The whole pipeline was run again with Qwen2.5-7B-Instruct as generator, attack translator and back-translator. Everything else was the same: snippets, prompts, sampling, watermark key, and the STEAM pool with the Turkish decoy. Results are in `results/*_7b_cuda.jsonl`, `results/metrics_7b_cuda.{json,log}` and `results/summary_{gluecos,spaeng}_7b.txt`.

The 7B vocabulary is larger (152,064 tokens against 151,936), so the same hash key gives **different green lists**. z-scores and γ_ℓ can be compared between the two runs, but individual texts cannot be scored across them.

**The 7B model follows the mixed-language prompts better.**

| | 1.5B | 7B |
|---|---|---|
| Hinglish-prompted output that is really Hinglish | 110/141 | 132/141 |
| Spanglish-prompted output that really code-switches | 6/112 | 25/112 (86 still pure Spanish) |
| English→"Hinglish" attack output in Devanagari | 65/141 | 2/141 |
| English→"Hinglish" attack that is a near-copy (left in English) | 49/141 | 76/141 |
| Hinglish→English attack that is a near-copy | 8/141 | 18/141 |

**The watermark is weaker but still detected without translation.**
- Mean z for Hinglish outputs falls from 10.8 to 7.7, and for English outputs from 7.9 to 5.7.
- A larger model is more confident (lower entropy), so δ = 2 shifts fewer token choices.
- AUC is still 0.995–1.000. At z > 4, 124/141 English, 140/141 Hinglish and 107/112 Spanglish outputs are flagged.
- No human text is flagged (0/394).

**Translation attack, on outputs that actually changed** (KGW raw z, AUC / TPR@1%):

| attack | 1.5B | 7B |
|---|---|---|
| Hinglish → English | 0.66 / 7% (n = 133) | 0.66 / 8% (n = 123) |
| English → Hinglish | 0.63 / 4% (n = 92) | 0.73 / 17% (n = 65) |
| Spanglish → English | 0.74 / 5% (n = 111) | **0.50 / 3%** (n = 95) |
| Spanglish → Spanish | 0.88 / 50% (n = 24) | 0.88 / 40% (n = 15) |

- **A better translator removes the watermark more completely for Spanglish → English.** AUC drops to chance.
- **The language-calibrated z_ℓ makes this worse here** (AUC_ℓ 0.33). Under the 7B key, human English chat from GLUECoS sits at γ_en = 0.544 green. Translated tweets sit lower, so calibrating on a different English domain pushes them below the null.
  - This is a key- and domain-specific bias, a reminder that γ_ℓ must be calibrated on text like the attacked text.
- **English → Hinglish looks easier to detect,** but only because the 7B "translation" usually keeps long English stretches.

**STEAM back-translation (7B)**

- **Calibration:**
  - γ for back-translations is 0.524–0.529 for every language, a little above 0.5 under this key.
  - The null max still has FPR 10.7% at z = 2.33 and 2.0% at z = 4. The calibrated threshold is τ* = 9.91, against 10.47 for 1.5B.
- **AUC of the max statistic, changed outputs only:**

| attack | raw | max | best single back-translation language |
|---|---|---|---|
| Spanglish → English | 0.33 | **0.80** | Spanish: 0.93 (1.5B: 0.94) |
| Hinglish → English | 0.56 | 0.61 | hinglish: 0.70 (1.5B: 0.58) |
| English → Hinglish | 0.63 | 0.63 | English: 0.75 (1.5B: 0.64) |
| Spanglish → Spanish | 0.94 | 0.87 | Spanish: 0.82 |

- **Back-translating into the source language recovers more with 7B.** This holds for Hindi, which barely moved with 1.5B: back-translating Hinglish→English text into Hinglish gives AUC 0.70.
  - Spanish recovery is as strong as before: 0.33 → 0.93 when scored in Spanish alone.
- **The max over 5 languages loses much of that gain.**
  - The decoy and wrong-language candidates add noise.
  - τ* ≈ 10 sets TPR@τ* to 0–3% everywhere.
- **The high threshold has the same cause as in section 3b.** Every human back-translation above z = 6 hit the 400-token cap in a degenerate loop: "Muahahaha…", "Bоооо…", "जजजजजा", and repeated Hinglish lines.
  - A bigger translator does not fix this.
  - Scoring unique token pairs once, or a repetition penalty, is still the needed fix.

**Bottom line:** the larger model makes the experiment more valid.
- It writes real code-switched text more often and translates more faithfully.
- The conclusions hold:
  - Code-switched watermarked text is detected as easily as monolingual text.
  - Real translation erases KGW.
  - Back-translation into the true source language recovers part of the signal: well for Spanish, now partly for Hinglish.
  - The STEAM max needs a repetition-robust score before its threshold is usable.

### 5. Model-size comparison: 1.5B vs 7B vs 14B

The pipeline was run a third time with Qwen2.5-14B-Instruct as generator, attack translator and back-translator. Results are in `results/*_14b_cuda.jsonl`, `results/metrics_14b_cuda.{json,log}` and `results/summary_{gluecos,spaeng}_14b.txt`. The job took 64 GB RAM and STEAM ran with batch 16. Generation took about 80 minutes and STEAM 37–54 minutes.

The 7B and 14B models have the same vocabulary size (152,064), so they share green lists. Human texts score identically under both. The 1.5B model has different green lists.

**Does the model write what was asked?**

| | 1.5B | 7B | 14B |
|---|---|---|---|
| Hinglish prompt → real Hinglish | 110/141 | 132/141 | **135/141** |
| Spanglish prompt → real code-switching | 6/112 | 25/112 | **49/112** |
| English→"Hinglish" attack is a near-copy (still English) | 49/141 | 76/141 | **23/141** |
| English→"Hinglish" attack really Hinglish | — | 43/141 | **109/141** |
| English→"Hinglish" attack in Devanagari | 65/141 | 2/141 | 1/141 |

**Untranslated watermarked text** (KGW raw z):

| | 1.5B | 7B | 14B |
|---|---|---|---|
| Hinglish: mean z, detected at z > 4 | 10.8, 141/141 | 7.7, 140/141 | 6.6, 138/141 |
| English: mean z, detected | 7.9, 141/141 | 5.7, 124/141 | 5.2, 110/141 |
| Spanglish prompt: mean z, detected | — | 6.5, 107/112 | 6.4, 106/112 |
| AUC (all conditions) | 1.000 | 0.995–1.000 | 0.993–1.000 |

- **The watermark gets weaker as the model gets larger,** because larger models are more confident (lower entropy) and δ = 2 moves fewer tokens.
- **AUC stays near 1.0, but TPR at the fixed z > 4 threshold falls:** 14B English detection is 78%.
- **Code-switched text is still detected at least as well as monolingual text at every size.**

**Translation attack, outputs that actually changed** (raw AUC / TPR@1%):

| attack | 1.5B | 7B | 14B |
|---|---|---|---|
| Hinglish → English | 0.66 / 7% (n = 133) | 0.66 / 8% (n = 123) | 0.64 / 4% (n = 135) |
| English → Hinglish | 0.63 / 4% (n = 92) | 0.73 / 17% (n = 65) | 0.62 / 6% (n = 118) |
| Spanglish → English | 0.74 / 5% (n = 111) | 0.50 / 3% (n = 95) | 0.62 / 6% (n = 103) |
| Spanglish → Spanish | 0.88 / 50% (n = 24) | 0.88 / 40% (n = 15) | 0.73 / 24% (n = 25) |

- **A real translation removes nearly all of the watermark at every size:** AUC 0.6–0.7 and TPR@1% at most 8% in the 1.5B and 14B rows.
- **Most differences between sizes come from how often the model copies instead of translating.** The 7B English→Hinglish row looks better only because the 7B model copied most of the English. Its 65 "changed" outputs are a smaller set, which favours detection.

**STEAM back-translation** (AUC on changed outputs: raw / max / best single language):

| attack | 1.5B | 7B | 14B |
|---|---|---|---|
| Spanglish → English | 0.79 / 0.90 / es 0.94 | 0.33 / 0.80 / es 0.93 | 0.47 / 0.80 / es 0.89 |
| Hinglish → English | 0.71 / 0.70 / en 0.65 | 0.56 / 0.61 / hinglish 0.70 | 0.54 / 0.65 / hinglish 0.75 |
| English → Hinglish | 0.59 / 0.63 / en 0.64 | 0.63 / 0.63 / en 0.75 | 0.50 / 0.65 / en 0.70 |
| τ* (99th pct of null max) | 10.47 | 9.91 | 2.91 |

- **Back-translating into the true source language recovers signal at every size.**
  - Spanish: AUC about 0.9.
  - Hinglish: it improves with model size, from 0.58 to 0.70 to 0.75. That is consistent with Hindi recovery being limited by translator quality.
- **The 14B τ* of 2.91 is luck, not an improvement.**
  - At 14B, 4 human back-translations still loop to the 400-token cap with z = 13–19; at 7B there were 7 above z = 5.
  - All four of the 14B loops happen to fall in the even (calibration) snippets, so none are among the held-out negatives.
  - With the threshold that low, TPR@τ* looks usable: 24% for Spanglish→English and 10% for Hinglish→English. A different calibration/negative split would push τ* back up to about 10. Read the AUC columns, not TPR@τ*, until repetition is handled.

**Conclusions across sizes.**
- **Larger models help most where it matters for this study:** they really code-switch (14B writes Spanglish 4× as often as 7B) and they really translate.
- **The core findings hold at all three sizes:**
  - Code-switched watermarked text is detected as easily as monolingual text.
  - Translation erases most of the KGW signal.
  - Back-translation into the source language recovers part of it, more for Spanish than Hindi. The Hindi gap narrows with a better translator.
- **What remains unreliable is the STEAM max-statistic threshold.** It is dominated by a handful of degenerate repetition loops in human back-translations, at every model size.

### 6. Fix: score each unique token pair once

Sections 3–5 showed the STEAM threshold is dominated by a few human back-translations stuck in loops ("Ne oldu? Ne oldu? …", "Muahahaha…"). Standard KGW scores every position, so one green (previous token, token) pair repeated 200 times counts as 200 independent tests.

`experiments/rescore_unique.py` rescores **every** text (watermarked, human, attacked, back-translated) for all three models, with each distinct pair counted at most once:
- This is the repeated-n-gram rule of Kirchenbauer et al. (2023, *On the Reliability of Watermarks*).
- z = (g_u − γn_u)/√(n_u γ(1−γ)) over the n_u distinct pairs.
- It reuses MarkLLM's own green lists on CUDA, so no new generation was needed. The job took 34 s.
- As a check, the recomputed all-position z matched every stored z to rounding (≤ 0.0005).
- Rescored copies are in `results/unique/`, and metrics are in `results/unique/metrics_{tr,7b,14b}_cuda.{json,log}`.

**The null distribution is fixed.**

| | 1.5B | 7B | 14B |
|---|---|---|---|
| τ* (99th pct of null max), all positions → unique pairs | 10.47 → **3.18** | 9.91 → **2.82** | 2.91 → **2.90** |
| Top 3 human null max, calibration half / negative half, unique pairs | ≤ 2.98 / ≤ 3.42 | ≤ 3.41 / ≤ 3.29 | ≤ 3.84 / ≤ 3.17 |
| Same, all positions | ≤ 7.96 / ≤ 9.76 | ≤ 17.97 / ≤ 16.97 | ≤ 19.17 / ≤ 3.61 |
| Null max FPR at the naive z = 2.33 | 15.3% → 5.1% | 10.7% → 4.1% | 6.6% → 3.6% |

- **The threshold no longer depends on which half the loops fall in.** The 14B τ* was low before only by luck; it is now low for every model.
- **The calibration offsets shrink as well**, because repeated common pairs had been biasing them.
  - γ for back-translations moves toward 0.5: 0.504–0.519, from 0.519–0.532.
  - 7B/14B γ_en moves from 0.544 to 0.524.

**Untranslated detection is unchanged or slightly better:** AUC 0.995–1.000. Watermarked text rarely repeats pairs, so it loses little.

**STEAM after the fix** (outputs that actually changed; AUC of max statistic, all positions → unique pairs; TPR at the new τ*):

| attack | 1.5B | 7B | 14B |
|---|---|---|---|
| Spanglish → English | 0.90 → 0.92, TPR **46%** | 0.80 → 0.90, TPR **42%** | 0.80 → 0.89, TPR **39%** |
| Spanglish → Spanish | 0.80 → 0.81, TPR 46% | 0.87 → 0.92, TPR 67% | 0.72 → 0.76, TPR 28% |
| Hinglish → English | 0.70 → 0.67, TPR 5% | 0.61 → 0.64, TPR 4% | 0.65 → 0.70, TPR 7% |
| English → Hinglish | 0.63 → 0.62, TPR 5% | 0.63 → 0.73, TPR 19% | 0.65 → 0.70, TPR 14% |

- **Best single back-translation language (unique pairs):**
  - Spanglish→English back into Spanish: 0.93 / 0.96 / 0.94.
  - Hinglish→English back into Hinglish: 0.73 (7B) and 0.79 (14B).
- **STEAM now works as a detector for Spanish.** Translating watermarked Spanglish into English drops raw TPR@1% to 2–10%. Back-translation with the calibrated max recovers 39–46% detection at 1% FPR.
  - That is the same order as the paper's KGW + STEAM gains.
- **Hindi recovery is real but modest:** AUC 0.70–0.79 at 14B, but TPR 7–14% at τ*.
  - The romanized-Hinglish token pairs the generator chose are hard to reproduce by translating back.
- **Standard KGW scoring is not robust to degenerate repetition.** Any max-over-candidates detector built on it should count unique pairs. That is the setting all remaining runs should use.

### 7. Wider back-translation pool: 21 languages (KGW, 14B, unique-pair scoring)

**Setup.**
- The 14B model back-translated every attacked and human text into 16 more languages, giving 21 in total:
  - Relatives of the sources: fr, pt, it, de.
  - Relatives of Hindi: ur (Perso-Arabic script), ur-roman, mr, bn.
  - Other scripts: ru, zh, ja, ko, ar.
  - Lower-resource: id, vi, sw.
- This took 4 GPU jobs of 0.9–1.7 h, followed by unique-pair rescoring.
- `metrics.py` merges the STEAM files. `--steam-languages` restricts the pool.
- Files: `results/unique/steam_*_14b_wide{A,B}_cuda.jsonl` and `results/unique/metrics_14b_wide_cuda.{json,log}`.

**Results** (outputs that actually changed):

| attack | AUC of max, 5 → 21 languages | TPR@τ*, 5 → 21 | top single languages (AUC) |
|---|---|---|---|
| Spanglish → English | 0.89 → 0.86 | 39% → 34% | **es 0.94**, pt 0.68, it 0.66 |
| Spanglish → Spanish | 0.76 → 0.70 | 28% → 28% | es 0.72, ja 0.67, ru 0.66 |
| Hinglish → English | 0.70 → 0.67 | 7% → 7% | **hinglish 0.79**, ur-roman 0.71, tr 0.62 |
| English → Hinglish | 0.70 → 0.67 | 14% → 9% | **en 0.75**, hinglish 0.70, ur-roman 0.63 |

- **The null max rises with pool size.** τ* goes from 2.90 to 3.12. At the naive z = 2.33, the false-positive rate of the null max is 16.8% (3.6% with 5 languages).
  - Each extra unrelated language adds a chance for an unwatermarked text to score high, and almost never adds signal.
- **The true source language is always the best candidate, and its closest relatives come next.**
  - Portuguese and Italian are next for Spanish source text.
  - Roman Urdu is next for Hinglish, at 0.71. It is the same spoken language in the same script family.
  - Urdu in Perso-Arabic script (0.59) and Marathi/Bengali in Devanagari or Bengali script do much worse. Script matters more than language family, because KGW green lists are keyed on token pairs.
- **Choosing a few languages beats searching many.** Picking the single best language on even snippets and testing on odd snippets gives:
  - Spanglish → English: es, AUC 0.94, TPR@τ* 57%.
  - Hinglish → English: hinglish, AUC 0.79.
  - English → Hinglish: en, AUC 0.71.
  - These beat the max over 21 languages (0.86 / 0.67 / 0.67), and also the max over 5.
- **This matches the STEAM paper's motivation for searching per text** rather than trying every language: candidate languages unrelated to the source only add noise. A detector that knows or guesses the source language does best.
  - That is easy for the watermark owner, who knows what language they generated in.

### 8. Other watermarking methods: Unigram, X-SIR and SIR-m (7B)

**Setup.** The same pipeline was rerun on Qwen2.5-7B-Instruct with three other MarkLLM watermarks (`METHOD=<m> experiments/run_model.sh Qwen/Qwen2.5-7B-Instruct 7b_<m>`): the same snippets, prompts, translation attack and 5-language STEAM pool.

| method | how the bias is chosen | config |
|---|---|---|
| **KGW** (baseline, sections 4 and 6) | green list seeded by the previous token | γ 0.5, δ 2 |
| **Unigram** (Zhao et al. 2023) | one fixed green list for every position | γ 0.5, δ 2 |
| **SIR-m** | semantic: a multilingual sentence embedding of the text so far (paraphrase-multilingual-mpnet, recomputed every 10 tokens) goes through X-SIR's transform model to give 300 bias values. Each token gets one of the 300 values at random. | δ 1, chunk 10 |
| **X-SIR** (He et al. 2024) | as SIR-m, but tokens that translate each other share a value | δ 1, chunk 10 |

- **Scoring:**
  - Unigram is scored with unique tokens, which is the analogue of section 6. Without this, the human 1% threshold is 4.16 rather than 2.36, because a repeated green token counts every time.
  - X-SIR and SIR-m scores are means of the bias values, not green counts. `metrics.py --family mean` calibrates them per language to a z_ℓ in the same way, using the mean and variance per scored token on human text.
  - All numbers below are calibrated (z_ℓ).
- **X-SIR on Qwen needed a new cluster mapping** (`experiments/xsir_qwen_mapping.py`).
  - X-SIR's released dictionary is in SentencePiece form, which doesn't match Qwen's byte-level BPE. So the MUSE dictionaries (de, fr, ja, zh, es, hi ↔ en) were re-encoded, keeping word pairs where both words are single Qwen tokens.
  - The result is 165,839 token pairs and 6,099 multi-token clusters, covering 25% of the vocabulary. For example, *movie*/*película* share a value.
  - **Hindi barely participates.** Devanagari words split into 4–6 Qwen tokens, so only 398 en↔hi pairs survive, against about 22k for en↔es. Romanized Hinglish has no dictionary at all.
  - SIR-m is the same mapping with no dictionary, which isolates what the clusters contribute.
- **Strength isn't matched.** X-SIR's default δ = 1 is half of KGW's δ = 2, so some of its lower untranslated detection is a weaker bias, not the method itself.
- Files: `results/{,steam_}{gluecos_mt,lince_spaeng}_7b_{unigram,xsir,sirm}_cuda.jsonl`, `results/unique/*_7b_unigram_cuda.jsonl`, `results/unique/metrics_7b_{,unigram_}cuda.{json,log}` and `results/metrics_7b_{xsir,sirm}_cuda.{json,log}`.

**Untranslated text** (AUC_ℓ / TPR@1%_ℓ):

| output | KGW | Unigram | SIR-m | X-SIR |
|---|---|---|---|---|
| Hinglish (GLUECoS) | 1.000 / 99% | 0.999 / 99% | 0.981 / 94% | 0.995 / 91% |
| English (GLUECoS) | 0.999 / 97% | 0.998 / 94% | 0.983 / 79% | 0.930 / 46% |
| Spanglish (LinCE) | 1.000 / 100% | 1.000 / 99% | 0.995 / 88% | 0.981 / 75% |
| English (LinCE) | 0.995 / 92% | 0.981 / 74% | 0.996 / 92% | 0.948 / 59% |
| Spanish (LinCE) | 1.000 / 100% | 0.997 / 99% | 0.994 / 85% | 0.953 / 59% |

**Translation attack, outputs that actually changed** (AUC_ℓ / TPR@1%_ℓ):

| attack | KGW | Unigram | SIR-m | X-SIR |
|---|---|---|---|---|
| Hinglish → English | 0.63 / 2% | **0.85** / 19% | **0.85** / 29% | 0.81 / 20% |
| English → Hinglish | 0.69 / 14% | 0.73 / 14% | 0.55 / 6% | **0.82** / 15% |
| Spanglish → English | 0.47 / 2% | 0.54 / 4% | **0.88** / 28% | 0.86 / 27% |
| Spanglish → Spanish | **0.93** / 40% | 0.92 / 53% | 0.85 / 36% | 0.89 / 25% |

**With STEAM back-translation, changed outputs.** The first figure is the AUC of the max over 5 languages, then TPR@τ*. The last row picks one back-translation language on even snippets and tests it on odd snippets (AUC / TPR@τ*).

| attack | KGW (τ* 2.82) | Unigram (τ* 2.36) | SIR-m (τ* 3.81) | X-SIR (τ* 3.47) |
|---|---|---|---|---|
| Hinglish → English | 0.64 / 4% | **0.79** / 16% | **0.81** / 9% | 0.77 / 9% |
| English → Hinglish | 0.73 / 19% | 0.78 / 25% | 0.74 / 6% | **0.81** / 3% |
| Spanglish → English | 0.91 / 42% | 0.84 / 34% | **0.93** / 22% | 0.89 / 14% |
| Spanglish → Spanish | 0.92 / 67% | 0.85 / 47% | 0.90 / 29% | 0.90 / 25% |
| one chosen language, Spanglish → English | es 0.93 / 56% | es 0.90 / 44% | **es 0.95 / 53%** | es 0.90 / 34% |
| one chosen language, Hinglish → English | hinglish 0.72 / 2% | en 0.79 / 9% | **en 0.83 / 27%** | en 0.79 / 14% |

**Findings.**
- **No method wins everywhere. Robustness to translation is paid for with weaker detection of untranslated text.**
  - Without an attack, KGW and Unigram detect nearly everything. The semantic methods reach AUC 0.93–0.996 but miss 6–54% at 1% FPR.
  - After translation it reverses. SIR-m and X-SIR keep AUC 0.81–0.88 on real translations, where KGW falls to chance on Spanglish → English (0.47).
- **The semantic methods keep the distribution shift but not the tail.**
  - Even where their AUC stays above 0.8, TPR at 1% FPR stays at 20–29%.
  - The bias moves every token's score a little rather than making a few tokens decisive. With about 200 tokens and δ = 1, translated text ends up only partly separated from human text.
- **On Qwen, the X-SIR clusters add little over SIR-m.**
  - SIR-m, with no dictionary, matches or beats X-SIR on Hinglish → English and Spanglish → English, with and without back-translation. So the robustness comes mostly from the multilingual sentence embedding: a translation has about the same embedding, hence about the same bias vector.
  - The exception is English → Hinglish (0.82 against 0.55, with non-overlapping CIs). That is surprising with only 398 en↔hi pairs.
  - A likely reason is that the clusters also join English synonyms through pivot languages (for example *film*/*movie* via *película*). The "Hinglish" translations keep many English words or swap them for synonyms.
  - A single mapping and seed can't confirm this.
- **Unigram's fixed green list survives Hinglish → English (0.85) but not Spanglish → English (0.54).**
  - Hinglish outputs are full of English words, and the translator keeps them. With a token-only green list, carried-over tokens keep their colour no matter what precedes them.
  - The Spanglish outputs are mostly Spanish, so almost nothing carries over.
- **Back-translation and semantic watermarks don't combine well when taking the max.**
  - Back-translations of human text score widely under X-SIR and SIR-m, with heavier tails than the binomial KGW count. That raises τ* to 3.5–3.8, against 2.4–2.8 for the count-based methods, and the naive z = 2.33 gives 5–8% false positives.
  - So the max over 5 languages often lowers TPR below the raw score.
  - **Choosing one language works:** SIR-m with es reaches AUC 0.95 and 53% TPR on Spanglish → English, which is KGW's best result (0.93 / 56%). SIR-m with en is the best Hinglish → English detector found so far (0.83 / 27%).
- **Generation quality is about the same.**
  - Repetition loops: 7, 10, 9 and 2 per 282 GLUECoS outputs for KGW, Unigram, X-SIR and SIR-m. LinCE has 0–3 per 336.
  - Mean length is 204–215 tokens for every method.
  - Real Hinglish: 130–137/141 outputs. Real Spanglish: 15–25/112.

## Example outputs

**Hinglish (GLUECoS snippet 42, CPU run).**

| text | z |
|---|---|
| Human: "mujhe Bellwethers ka character sabse mast laga, mujhe pata hai wo buri thi usme magar Jenny Slate ne bohot accha kaam kia" | −0.6 |
| Watermarked: "Jab Judy ne Nick ne Zootropolis ke police department ko join karne se prasta hai, toh toh waise doobkar dekh sakte hain…" | 12.4 |
| Translated to English: "When Judy joins Nick in the Zootopia Police Department, she can see their lives from afar…" | −0.7 |

**Typical GPU Hinglish output.** It is code-switched in form but only half coherent: *"Kaise ho yaar? Kisi ne unki film jo apna aur takra aur mohabbat dhadkar kiya. Isliye mere sath aapka pasand kiya tha and her charater…"*

**Spanglish request answered in Spanish.**
- Human tweets: *"That's a good question pero creo que either way me gustan jaja y a ti? … Si una nena quiere tirarse una foto en traje de baño, it's not ur problem"*
- Watermarked reply (z = 8.0), entirely Spanish: *"¡Que interesante pregunta, pero pienso que a veces es igual que otra! Y a ti? 😜 No voy a estar siempre arriba de tu cinturón…"*
- Translated to English (z = 0.5): *"That interesting question, but sometimes it feels just like another one!…"*
- Translated to Spanish (z = 2.3): a paraphrase, *"¡Wow, esa pregunta tan interesante…"*
- The function-word heuristic labeled this reply "code-switched" even though it is Spanish, so the 6/112 Spanglish count is an upper bound.

## Caveats

- **Weak model for both generation and translation.** Qwen2.5-1.5B rarely writes Spanglish, writes half-coherent Hinglish, and its Hindi translations are often unrelated to the source. Low z-scores after "translation" therefore partly measure rewriting, not faithful translation. The paper uses Google Translate.
- **Rough language labels.** Language is assigned by function-word heuristics (`langcheck.py`): a Hindi function-word share ≥ 0.10 for Hinglish, the Spanish share of English+Spanish function words for Spanglish, and Devanagari character count for Hindi. Spot checks match for Hinglish; for Spanglish the heuristic overcounts.
- **Few negatives.** 196 held-out human texts (394 in total) make TPR@1% and τ* coarse. γ_ℓ for back-translation languages is estimated from model back-translations of human text, not from native human text as in the paper's mC4 calibration.
- **Short human baselines.** Human snippets are about 100–145 tokens, against about 210 for watermarked texts. AUC compares z-scores, which already scale with √n, but length is not matched.
- **Single seed** per condition. Different devices behave as different keys.
- **Not the full STEAM.** It uses a 5-language pool evaluated exhaustively instead of 126 languages with Bayesian optimisation. Human texts are mixed-language (English, Hinglish, Spanglish), so the null hypothesis is not specific to the attack language.

## Next steps

1. Use a stronger generator, or put example lines in the prompt, so the model reliably writes Spanglish and Hinglish. Drop outputs that fail a language check.
2. Use a real MT system (NLLB-200, or a larger instruction model) for both the attack and back-translation. The paper reports NLLB results.
3. Collect more human negatives per language, including native Spanish and Hindi such as mC4, to tighten TPR@1% and τ*. Match lengths.
4. Run multiple seeds and keys. Match watermark strength across methods (equal perplexity or δ) before comparing them (section 8 used each method's default δ). Try X-KGW. Build an X-SIR dictionary for romanized Hinglish and for multi-token Hindi words.

## Appendix: CPU pilot (20 GLUECoS snippets, different effective key)

On CPU, all 40 watermarked outputs were flagged (mean z: English 7.8, Hinglish-prompted 10.0) and no human text was. Only 8/20 Hinglish-prompted outputs were real Hinglish. Real translations kept no detectable watermark: 0/28 flagged, mean z 0.35–1.0. Near-copies kept it in 11/12 cases. See `results/gluecos_mt.jsonl`.

## Files and reproduction

| file | purpose |
|---|---|
| `experiments/gluecos_mt.py` | Hinglish/English generation + translation attack (GLUECoS MT_EN_HI) |
| `experiments/lince_spaeng.py` | Spanglish/English/Spanish generation + translation attack (LinCE) |
| `experiments/steam.py` | back-translation of attacked and human texts into the 5-language pool |
| `experiments/run_model.sh` | submits the full GPU pipeline for any `--model` (outputs tagged, e.g. `_7b_cuda`) |
| `experiments/rescore_unique.py` | rescores every text counting each unique (previous token, token) pair once; writes `results/unique/` (GPU, no model weights) |
| `experiments/metrics.py` | AUC, TPR@1%, z_ℓ calibration, STEAM max statistic and τ*; `--json` writes `results/metrics_cuda.json` |
| `experiments/summarize.py`, `summarize_spaeng.py` | z-score tables, split by language actually written and by copy vs translation |
| `experiments/xsir_qwen_mapping.py` | builds X-SIR / SIR-m token→cluster mappings for the Qwen tokenizer (`configs/xsir/`) |
| `configs/{kgw,unigram,xsir,sirm}.json` | watermark configs selected with `--method` |
| `experiments/langcheck.py` | language and near-copy heuristics shared by the above |
| `results/*_cuda.jsonl` | all texts and detections (GPU key); `results/gluecos_mt.jsonl` is the CPU pilot |

```sh
# Spanish–English data (Hugging Face rate-limits this cluster's IP; pause between requests)
D=~/GLUECoS/Data/Original_Data/LinCE_spaeng; mkdir -p $D
curl -L -o $D/lid_spaeng_validation.parquet \
  "https://huggingface.co/datasets/lince-benchmark/lince/resolve/refs%2Fconvert%2Fparquet/lid_spaeng/validation/0000.parquet"

# GPU runs (torch 2.6 cu124 has no B200 support, so request L40S/H100); each job takes about 5–22 minutes
G="-p mit_normal_gpu --gres=gpu:l40s:1 -c 4 --mem=16G -t 2:00:00"
sbatch $G -o results/gluecos_mt_cuda.log --wrap ".venv/bin/python experiments/gluecos_mt.py --offline --device cuda --n 200 --out results/gluecos_mt_cuda.jsonl"
sbatch $G -o results/lince_spaeng_cuda.log --wrap ".venv/bin/python experiments/lince_spaeng.py --offline --device cuda --out results/lince_spaeng_cuda.jsonl"
# after both finish:
for d in gluecos_mt lince_spaeng; do
  sbatch $G -o results/steam_${d}_cuda.log --wrap ".venv/bin/python experiments/steam.py --offline --device cuda --out results/steam_${d}_cuda.jsonl results/${d}_cuda.jsonl"
done

# larger model (section 4): download once, then submit the 4 chained jobs (~45 min generation, ~20 min STEAM)
.venv/bin/hf download Qwen/Qwen2.5-7B-Instruct
experiments/run_model.sh Qwen/Qwen2.5-7B-Instruct 7b
MEM=64G BATCH=16 experiments/run_model.sh Qwen/Qwen2.5-14B-Instruct 14b   # after: hf download Qwen/Qwen2.5-14B-Instruct
.venv/bin/python experiments/metrics.py results/{gluecos_mt,lince_spaeng}_7b_cuda.jsonl \
  --steam results/steam_{gluecos_mt,lince_spaeng}_7b_cuda.jsonl --json results/metrics_7b_cuda.json

# unique-pair rescoring (section 6): ~1 minute on a GPU, then metrics on the copies
sbatch -p mit_normal_gpu --gres=gpu:l40s:1 -c 2 --mem=16G -t 1:00:00 -o results/rescore_unique.log --wrap ".venv/bin/python experiments/rescore_unique.py"
U=results/unique; .venv/bin/python experiments/metrics.py $U/{gluecos_mt,lince_spaeng}_14b_cuda.jsonl \
  --steam $U/steam_{gluecos_mt,lince_spaeng}_14b_cuda.jsonl --json $U/metrics_14b_cuda.json   # likewise _7b, and 1.5B with steam_*_tr

# other watermarks (section 8): X-SIR needs the transform model in .venv/share/markllm/watermark/xsir/model/,
# MUSE en-es/es-en/en-hi/hi-en dictionaries in .../xsir/dictionary/download/, and sentence-transformers
.venv/bin/python experiments/xsir_qwen_mapping.py
for m in unigram xsir sirm; do METHOD=$m experiments/run_model.sh Qwen/Qwen2.5-7B-Instruct 7b_$m; done
.venv/bin/python experiments/rescore_unique.py --method unigram --device cpu --model Qwen/Qwen2.5-7B-Instruct \
  --gen {gluecos_mt,lince_spaeng}_7b_unigram_cuda --steam steam_{gluecos_mt,lince_spaeng}_7b_unigram_cuda
.venv/bin/python experiments/metrics.py $U/{gluecos_mt,lince_spaeng}_7b_unigram_cuda.jsonl \
  --steam $U/steam_{gluecos_mt,lince_spaeng}_7b_unigram_cuda.jsonl --json $U/metrics_7b_unigram_cuda.json
for m in xsir sirm; do .venv/bin/python experiments/metrics.py --family mean results/{gluecos_mt,lince_spaeng}_7b_${m}_cuda.jsonl \
  --steam results/steam_{gluecos_mt,lince_spaeng}_7b_${m}_cuda.jsonl --json results/metrics_7b_${m}_cuda.json; done

# monolingual control (REPORT.md section 6.6): FLORES-200 en/es/hi-deva, all four methods at 7B
for m in "" _unigram _xsir _sirm; do METHOD=${m#_} DATASETS=flores_mono experiments/run_model.sh Qwen/Qwen2.5-7B-Instruct 7b$m; done  # METHOD empty = kgw
sbatch -p mit_normal_gpu --gres=gpu:l40s:1 -c 2 --mem=16G -t 1:00:00 -o results/rescore_flores.log --wrap ".venv/bin/python experiments/rescore_unique.py --model Qwen/Qwen2.5-7B-Instruct --gen flores_mono_7b_cuda --steam steam_flores_mono_7b_cuda"
.venv/bin/python experiments/rescore_unique.py --method unigram --device cpu --model Qwen/Qwen2.5-7B-Instruct --gen flores_mono_7b_unigram_cuda --steam steam_flores_mono_7b_unigram_cuda
for m in "" _unigram; do .venv/bin/python experiments/metrics.py $U/flores_mono_7b${m}_cuda.jsonl --steam $U/steam_flores_mono_7b${m}_cuda.jsonl --json $U/metrics_flores_7b${m}_cuda.json; done
for m in xsir sirm; do .venv/bin/python experiments/metrics.py --family mean results/flores_mono_7b_${m}_cuda.jsonl --steam results/steam_flores_mono_7b_${m}_cuda.jsonl --json results/metrics_flores_7b_${m}_cuda.json; done

# NLLB translator (REPORT.md section 6.7): hf download facebook/nllb-200-distilled-{600M,1.3B} first (~1.5 h on one L40S)
sbatch -p mit_normal_gpu --gres=gpu:l40s:1 -c 4 --mem=32G -t 6:00:00 -o results/nllb_flores.log --wrap ".venv/bin/python experiments/nllb_pipeline.py --gen flores_mono_7b{,_unigram,_xsir,_sirm}_cuda --methods kgw unigram xsir sirm"
# then rescore_unique / metrics exactly as above on the *_nllb_cuda stems (metrics_flores_7b{,_unigram,_xsir,_sirm}_nllb_cuda)

# tables
.venv/bin/python experiments/summarize.py results/gluecos_mt_cuda.jsonl
.venv/bin/python experiments/summarize_spaeng.py
.venv/bin/python experiments/metrics.py --json results/metrics_cuda.json
```

## 14B counterparts of the 7B-only experiments (2026-12-14)

```bash
bash experiments/run_14b.sh 0                     # replicate 0: 31 jobs (incl. third-language attack, unwatermarked baselines)
bash experiments/run_14b.sh 1 <r14_nllb_r0 jobid> # replicate 1: 25 jobs; NLLB waits for replicate 0's (shared cache)
sbatch -p mit_normal -c 1 --mem=1G -t 0:15:00 -J r14_finish --dependency=afterany:$(cat results/replicates/r14_jobs_r0.txt) \
  --wrap "bash experiments/r14_finish.sh"         # later: replicate 2, then scoring + summary + quality.py --size 14b score
```
