# Watermarking code-switched text under translation: Hinglish and Spanglish

This report covers all work to date: methods, then results.
- The full lab notebook, in chronological order, is `experiments/gluecos_mt_report.md`. It has every table, per-run file name and reproduction command.
- The metrics follow Mohamed & Gubri (2025), *Multilingual watermarking* (arXiv 2510.18019, `multilingual-watermarking.pdf`).

## 1. Questions and summary

**Questions.**
1. Are LLM text watermarks still detectable when the watermarked text is **code-switched**, that is, Hindi–English ("Hinglish") or Spanish–English ("Spanglish")?
2. Does **translating** the text remove the watermark?
3. Can **STEAM-style back-translation** recover it?
4. Which **watermarking method** holds up best?
5. Do the answers change for **monolingual** Spanish and Hindi?

**Findings.**
- **Code-switching does not hurt detection.**
  - KGW detects watermarked Hinglish and Spanglish with AUC ≈ 1.00 at every model size.
  - Hinglish outputs score *higher* than English outputs from the same prompts (mean z 10.8 against 7.9 with Qwen2.5-1.5B).
- **Translation erases KGW.** On outputs the translator really changed, AUC falls to 0.5–0.7 and TPR at 1% FPR falls to 2–10%. This holds for 1.5B, 7B and 14B translators.
- **Back-translation into the source language recovers part of the signal, much more for Spanish than for Hindi.**
  - Spanglish→English back-translated into Spanish: AUC about 0.93, and about 40–57% detection at 1% FPR.
  - Hinglish→English back-translated into Hinglish: AUC 0.58 → 0.70 → 0.79 as the translator grows from 1.5B to 14B, but TPR stays at or below 19%.
- **STEAM's max statistic needs repetition-robust scoring.**
  - Greedy back-translations of *human* text sometimes fall into loops ("Ne oldu? Ne oldu? …"). These inflate KGW z to 10–19 and push the calibrated threshold to about 10.
  - Counting each distinct (previous token, token) pair once brings τ* down to about 3 for all models and makes it stable.
- **More candidate languages make things worse.** Going from 5 to 21 back-translation languages lowers AUC and raises the threshold. Picking the single best language, which is nearly always the true source language, beats the max over all of them.
- **Semantic watermarks survive translation better, at a price.**
  - SIR-m and X-SIR seed the bias from a multilingual sentence embedding. They keep AUC 0.81–0.88 after translation, where KGW keeps 0.47–0.69.
  - But they detect only 46–94% of *untranslated* text at 1% FPR, against 92–100% for KGW, and at most 29% of translated text.
  - On Qwen, X-SIR's cross-lingual token clusters add little over SIR-m.
- **The best detector found so far is SIR-m plus back-translation into the source language.**
  - Spanglish→English: AUC 0.95, 53% TPR.
  - Hinglish→English: AUC 0.83, 27% TPR.
- **Monolingual control (FLORES-200 Spanish and Hindi, 7B):**
  - Translation erases every watermark there too.
  - The semantic watermarks lose their robustness: SIR-m is at chance, and X-SIR keeps only 0.63–0.69 on Spanish.
  - KGW plus source-language back-translation is the best detector: Spanish→English 0.93 / 41%, English→Spanish 0.97 / 64%.
  - Devanagari Hindi is weak at every stage. Untranslated KGW detection is 64% at 1% FPR, and back-translation recovers at most 0.69 AUC. Qwen's per-character tokenization leaves few distinct tokens to score.
- **With a dedicated translator (NLLB-200 1.3B attacks, 600M back-translates; FLORES, 7B):**
  - The attack still erases every watermark.
  - KGW plus source-language back-translation now recovers 0.96–0.98 AUC and 53–71% TPR for Spanish and English round trips.
  - The round trip through Hindi improves the most: English → Hindi → English goes from 0.68 / 7% to 0.94 / 38%. Hindi-source text is still hard (0.78 / 15%).
  - The Qwen-translator results understated what back-translation can recover.
- **With a different LLM translator (Aya-Expanse-8B attacks and back-translates; code-switched, 7B):**
  - Aya translates far more faithfully (124/141 English → Hinglish outputs are real Hinglish, against 43 with Qwen), and still erases KGW (0.44–0.56 AUC into or out of Hinglish).
  - SIR-m keeps 0.83–0.87 AUC after translation into English, so its robustness on code-switched text is not an artefact of the generator translating its own text.
  - SIR-m plus one chosen back-translation language is the best detector in every direction: Spanglish → English 0.95 / 60%, English → Hinglish 0.85 / 31%, Hinglish → English 0.82 / 23%. KGW still recovers Hinglish poorly (0.60 / 1%).
- **Translating into an unrelated language is no safer for the watermark than translating within the pair (section 6.9).** Rereading STEAM back-translations as two-step attacks (e.g. Hinglish → English → Turkish), KGW and Unigram end at 0.41–0.59 AUC, and KGW stays at 0.42–0.68 across 21 languages at 14B. SIR-m and X-SIR keep 0.60–0.77. A direct one-step attack into German, Turkish and Chinese confirms this: KGW and Unigram end at 0.41–0.72 AUC with at most 12% detected, and SIR-m and X-SIR keep 0.51–0.84, lowest into Chinese.

## 2. Related work

**Logit-based watermarks.**
- **KGW** (Kirchenbauer et al., 2023): a key and the preceding token(s) seed a pseudo-random "green" subset of the vocabulary. Green logits get a bias δ, and detection is a one-proportion z-test on the green count.
  - The follow-up (Kirchenbauer et al., 2024) studies reliability under paraphrasing and copy-paste. It recommends ignoring repeated n-grams when scoring, which is the rule section 6.4 applies to STEAM's null distribution.
- **Unigram** (Zhao et al., 2023) fixes one global green list, which gives provable robustness to edits.
- **Other directions:**
  - Unbiased or distribution-preserving schemes (Hu et al., 2023; Wu et al., 2024).
  - Sampling-based, distortion-free schemes such as EXP and ITS (Kuditipudi et al., 2024).
  - Google DeepMind's SynthID-Text, deployed in production (Dathathri et al., 2024).
- **Survey:** Liu et al. (2024b).
- **Tooling:** the MarkLLM toolkit (Pan et al., 2024), which supplies every implementation used here.

**Semantic watermarks.** These seed the bias from the *meaning* of the context rather than its exact tokens, so the watermark survives rewording.
- **SIR** (Liu et al., 2024a) maps a sentence embedding of the prefix, through a trained transform network, to a per-token bias vector.
- **Related designs:** SemStamp (Hou et al., 2024), SemaMark (Ren et al., 2024), and context-aware, locality-sensitive-hashing green lists (Guo et al., 2024).
- These target paraphrasing *within* one language. Translation changes the whole token distribution and is a harder attack.

**Watermarks under translation.**
- **He et al. (2024)** introduced the cross-lingual watermark removal attack (CWRA): ask for the text in one language, then translate it.
  - They showed that KGW-family watermarks lose most of their signal.
  - They proposed **X-SIR**, which gives tokens that translate each other the same bias, using bilingual-dictionary clusters.
  - Our SIR-m is their ablation with no clusters.
- **Al Ghanim et al. (2025)** compare KGW, Unigram, EXP and X-SIR under cross-lingual manipulations. Han et al. (2025) assess SynthID-Text under back-translation.
- **Mohamed & Gubri (2025)** show that these defences are evaluated mainly on high-resource languages, and that X-SIR's clusters break down with tokenizers that split many languages into sub-word pieces.
  - They propose **STEAM**: back-translate a suspect text into candidate languages, score each with language-calibrated z, take the maximum, and calibrate its threshold on human text.
  - Their metrics (AUC, TPR@1%, z_ℓ) and the STEAM detector are what this project implements.
- **How this project differs from that work:**
  - Our source texts are *code-switched* (Hinglish, Spanglish) rather than monolingual English.
  - Attack and back-translation use an open LLM instead of Google Translate.
  - We find, as they predict, that X-SIR's clusters barely reach Devanagari Hindi under Qwen's byte-level BPE.
  - To our knowledge, earlier watermark-robustness studies use monolingual source text.

**Code-switching data and LLMs.**
- **GLUECoS** (Khanuja et al., 2020) and **LinCE** (Aguilar et al., 2020) are the standard code-switching benchmarks. Our Spanglish tweets come from the second shared task on language identification in code-switched data (Molina et al., 2016), distributed through LinCE.
- Multilingual LLMs remain weak at producing and understanding code-switched text (Zhang et al., 2023; Yong et al., 2023). That matches how often our smaller models answered a Spanglish prompt in plain Spanish (section 6.1).
- **FLORES-200** (NLLB Team, 2022) supplies the parallel monolingual English/Spanish/Hindi control set.

**Tokenization across languages.**
- Subword tokenizers spend far more tokens on some languages and scripts than others (Petrov et al., 2023; Ahia et al., 2023).
- For watermarking this matters in three ways:
  - Token count sets detection power.
  - Generation budgets in tokens mean different amounts of content per language.
  - Dictionary-based schemes such as X-SIR only link words that are single tokens.
- All three show up here: Devanagari Hindi costs Qwen2.5 (Qwen Team, 2024) about one token per character.

**References**
- Aguilar, G., Kar, S., & Solorio, T. (2020). LinCE: A centralized benchmark for linguistic code-switching evaluation. *LREC 2020*.
- Ahia, O., Kumar, S., Gonen, H., Kasai, J., Mortensen, D., Smith, N., & Tsvetkov, Y. (2023). Do all languages cost the same? Tokenization in the era of commercial language models. *EMNLP 2023*.
- Al Ghanim, M., Xue, J., Hastuti, R. P., Zheng, M., Solihin, Y., & Lou, Q. (2025). Evaluating the robustness and accuracy of text watermarking under real-world cross-lingual manipulations. *Findings of EMNLP 2025*.
- Dathathri, S., See, A., Ghaisas, S., et al. (2024). Scalable watermarking for identifying large language model outputs. *Nature* 634, 818–823.
- Guo, Y., Tian, Z., Song, Y., Liu, T., Ding, L., & Li, D. (2024). Context-aware watermark with semantic balanced green-red lists for large language models. *EMNLP 2024*.
- Han, X., Li, Q., Ni, J., & Zulkernine, M. (2025). Robustness assessment and enhancement of text watermarking for Google's SynthID. arXiv:2508.20228.
- He, Z., Zhou, B., Hao, H., Liu, A., Wang, X., Tu, Z., Zhang, Z., & Wang, R. (2024). Can watermarks survive translation? On the cross-lingual consistency of text watermark for large language models. *ACL 2024*.
- Hou, A., Zhang, J., He, T., et al. (2024). SemStamp: A semantic watermark with paraphrastic robustness for text generation. *NAACL 2024*.
- Hu, Z., Chen, L., Wu, X., Wu, Y., Zhang, H., & Huang, H. (2023). Unbiased watermark for large language models. arXiv:2310.10669.
- Khanuja, S., Dandapat, S., Srinivasan, A., Sitaram, S., & Choudhury, M. (2020). GLUECoS: An evaluation benchmark for code-switched NLP. *ACL 2020*.
- Kirchenbauer, J., Geiping, J., Wen, Y., Katz, J., Miers, I., & Goldstein, T. (2023). A watermark for large language models. *ICML 2023*.
- Kirchenbauer, J., Geiping, J., Wen, Y., Shu, M., Saifullah, K., Kong, K., Fernando, K., Saha, A., Goldblum, M., & Goldstein, T. (2024). On the reliability of watermarks for large language models. *ICLR 2024*.
- Kuditipudi, R., Thickstun, J., Hashimoto, T., & Liang, P. (2024). Robust distortion-free watermarks for language models. arXiv:2307.15593.
- Liu, A., Pan, L., Hu, X., Meng, S., & Wen, L. (2024a). A semantic invariant robust watermark for large language models. *ICLR 2024*.
- Liu, A., Pan, L., Lu, Y., et al. (2024b). A survey of text watermarking in the era of large language models. arXiv:2312.07913.
- Molina, G., AlGhamdi, F., Ghoneim, M., Hawwari, A., Rey-Villamizar, N., Diab, M., & Solorio, T. (2016). Overview for the second shared task on language identification in code-switched data. *Workshop on Computational Approaches to Code Switching (EMNLP 2016)*.
- Mohamed, A., & Gubri, M. (2025). Is multilingual LLM watermarking truly multilingual? Scaling robustness to 100+ languages via back-translation. arXiv:2510.18019.
- NLLB Team, Costa-jussà, M. R., et al. (2022). No language left behind: Scaling human-centered machine translation. arXiv:2207.04672.
- Pan, L., Liu, A., He, Z., et al. (2024). MarkLLM: An open-source toolkit for LLM watermarking. *EMNLP 2024 System Demonstrations*.
- Petrov, A., La Malfa, E., Torr, P., & Bibi, A. (2023). Language model tokenizers introduce unfairness between languages. *NeurIPS 2023*.
- Qwen Team (2024). Qwen2.5 technical report. arXiv:2412.15115.
- Ren, J., Xu, H., Liu, Y., Cui, Y., Wang, S., Yin, D., & Tang, J. (2024). A robust semantics-based watermark for large language model against paraphrasing. arXiv:2311.08721.
- Wu, Y., Hu, Z., Guo, J., Zhang, H., & Huang, H. (2024). A resilient and accessible distribution-preserving watermark for large language models. arXiv:2310.07710.
- Yong, Z.-X., Zhang, R., Forde, J. Z., et al. (2023). Prompting multilingual large language models to generate code-mixed texts: The case of South East Asian languages. *Workshop on Computational Approaches to Linguistic Code-Switching (CALCS) 2023*.
- Zhang, R., Cahyawijaya, S., Cruz, J. C. B., Winata, G. I., & Aji, A. F. (2023). Multilingual large language models are not (yet) code-switchers. *EMNLP 2023*.
- Zhao, X., Ananth, P., Li, L., & Wang, Y.-X. (2023). Provable robust watermarking for AI-generated text. arXiv:2306.17439.

## 3. Threat model

The experiments follow the standard setting for LLM watermarking under a translation attack (He et al., 2024; Mohamed & Gubri, 2025), with code-switched text as the new ingredient. This section fixes who the parties are, what each one knows and can do, and what counts as success, so the numbers in section 6 can be read against it.

**Parties.**
- **Provider.** Runs the generator (Qwen2.5-{1.5B, 7B, 14B}-Instruct here) behind an interface that only returns text, and watermarks every output with a secret key. The key is the KGW/Unigram hash key; for X-SIR and SIR-m it is the token→slot mapping together with the embedder and transform network.
- **Detector.** The provider, or a third party it trusts with the key, such as a platform checking submissions. Detection is *private-key*: it needs the key and the generator's tokenizer, but not the prompt, the model weights or the original output.
- **Adversary.** A user who obtains watermarked text and wants to publish it without it being attributed to the model, while keeping its meaning. Typical cases: a student or content farm submitting generated text, or the cross-lingual case of He et al. (2024), where someone asks the model in one language and wants the result in another.
- **Honest code-switching writers.** Bilingual people who naturally write Hinglish or Spanglish. They are not adversaries, but they are the population whose text must *not* be flagged, so they define the false-positive side.

**What the adversary knows and can do.**
- **Black-box text access only.** The adversary sees the watermarked text. They do not know the key, cannot see logits, and cannot query the detector (no oracle), so they cannot test whether an attack worked before publishing.
- **They know a watermark may be present, but not which scheme** or its parameters, and they do not adapt the attack to it.
- **One attack: a single translation** of the whole text by an unwatermarked translator they control. The translators tested are:
  - the same model family without the watermark (Qwen 1.5B, 7B, 14B; sampled decoding, as a user would get from an open-weights copy);
  - a dedicated MT model (NLLB-200 1.3B, monolingual FLORES only);
  - a different instruction-tuned LLM (Aya-Expanse-8B, code-switched data).
- **Directions.** Code-switched → monolingual (Hinglish → English, Spanglish → English or Spanish), monolingual → code-switched (English → Hinglish), and between monolingual languages (FLORES: es/hi → en, en → es/hi). The adversary accepts that the published text is in a different language or mix from what the model wrote.
- **Budget.** One pass, no iteration, no human editing. Each attacked text is evaluated once.

**What the detector knows and can do.**
- **Key and generator tokenizer**, as above.
- **The generation language is known to the provider** (it is in the request), but the language of the *published* text, the translator used and the attack direction are not. The held-out language selection of section 5.7 uses knowledge of the attack type and is therefore an optimistic variant; the max over the whole pool (s_max) assumes nothing about it.
- **Its own translator for STEAM back-translation.** The detector translates a suspect text into each language in a fixed candidate pool (5 languages by default, 21 in the wide 14B pool, 4 for NLLB) and takes the maximum calibrated score. In the Qwen and Aya runs the back-translator is the same model as the attacker's translator, which favours the detector; in the NLLB runs it is a different, smaller model (600M against 1.3B).
- **Calibration data.** Human text in the same languages and domain as the suspect text, including the detector's own back-translations of that human text. Thresholds are set on half of the human texts and evaluated on the other half (section 5.7).
- **No access to the original output**, so retrieval-style defences (looking up a database of generated texts) are out of scope.

**Success criteria.**
- **Detector:** a high true-positive rate at a **1% false-positive rate** on held-out human text of the same corpus (TPR@1%), and a high AUC. For STEAM the 1% is enforced end to end, on the human texts' own maximum over back-translations (τ\*), so the cost of trying several languages is charged to the detector.
- **Adversary:** the attacked text is scored no higher than human text (AUC near 0.5, TPR@1% near 1%), *and* it is a real translation. Outputs the translator barely changed (character similarity ≥ 0.5 to the watermarked source, section 5.4) are removed from the attack results. They would be detected trivially, so dropping them makes the reported attack results slightly favourable to the adversary.
- **Honest writers:** human code-switched text is scored against human text of its own language and corpus, so the false-positive rate on Hinglish and Spanglish writers is 1% by construction. Whether a detector calibrated only on English would wrongly flag them is reflected in the per-language γ_ℓ differences (section 5.7), not tested as a separate attack.

**Out of scope.** The following are not tested, and the results say nothing about them:
- paraphrasing within one language, word substitution, emoji or character-insertion attacks, and other attacks designed against a specific watermark;
- adaptive adversaries with detector access, or with knowledge of the key or the X-SIR mapping;
- chains of several translations, or pivoting through a language outside the detector's pool on purpose;
- partial attacks: mixing watermarked and human text, or translating only part of a text;
- spoofing (making human text look watermarked) and key extraction;
- human post-editing of the translation.

## 4. Data

Three corpora are used. Two are code-switched; the third is a monolingual control with parallel human text in every language.

| | Hindi–English (GLUECoS) | Spanish–English (LinCE) | Monolingual (FLORES-200) |
|---|---|---|---|
| source | GLUECoS MT_EN_HI (CMU Hinglish Document-Grounded movie chat), `valid` split | LinCE `lid_spaeng` validation tweets (Molina et al., 2016 shared task) | FLORES-200 (NLLB Team, 2022) dev + devtest: Wikinews, Wikivoyage and Wikibooks sentences professionally translated into every language |
| why this source | parallel English and Hinglish versions of every line | GLUECoS EN-ES tasks are unusable (tweet IDs only, or a dead corpus URL) | the same content in English, Spanish and Hindi, so the three human versions are directly comparable |
| unit ("snippet") | 6 consecutive dialogue turns, labelled `A:` / `B:`, taken at a fixed stride through the split | 5 consecutive tweets | one whole source article (3–6 consecutive sentences sharing a URL), alternating dev and devtest |
| selection | turn pairs with ≤ 2 words on either side dropped | tweets with ≥ 8 words and ≥ 2 English (`lang1`) and ≥ 2 Spanish (`lang2`) tokens by the gold LID tags; 560 tweets | articles with ≥ 3 sentences |
| number of snippets | 141 | 112 | 200 |
| languages / script | English, and romanized Hinglish (no Devanagari) | Spanglish in Latin script | English, Spanish, Hindi in Devanagari |
| cleaning | none | URLs removed, `@mentions` → `@user`, tokenizer spacing undone | none |
| human texts (negatives) | English and Hinglish version of each snippet (282) | the original tweets (112) | all three language versions of each article (600) |
| mean human length (Qwen tokens) | about 100–145 | about 100–145 | en 102, es 155, hi 440 |

**Calibration and held-out split.** Human texts are split by snippet parity, so no text is used for both:
- **Even snippets** calibrate the per-language null statistics (section 5.7).
- **Odd snippets** are the held-out negatives for AUC, TPR@1% and τ*. That gives 196 texts for the code-switched data (70 odd GLUECoS snippets × 2 languages + 56 odd LinCE snippets) and 300 for FLORES (100 odd articles × 3 languages).

## 5. Methods

### 5.1 Overview of runs

Every run has the same structure:
1. Generate a watermarked text per snippet and prompt language.
2. Translate it without a watermark (the attack).
3. Back-translate each attacked text and each human text into a pool of candidate languages (STEAM).
4. Score every text with the watermark detector, then compute calibrated metrics.

| model | data | watermarks | attack / back-translation translator | STEAM pool |
|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | GLUECoS, LinCE | KGW | Qwen 1.5B / Qwen 1.5B | 5 languages (French decoy, then Turkish decoy) |
| Qwen2.5-7B-Instruct | GLUECoS, LinCE | KGW, Unigram, SIR-m, X-SIR | Qwen 7B / Qwen 7B | 5 languages |
| Qwen2.5-7B-Instruct | FLORES | KGW, Unigram, SIR-m, X-SIR | Qwen 7B / Qwen 7B | 5 languages |
| Qwen2.5-7B-Instruct | GLUECoS, LinCE (same outputs) | KGW, Unigram, SIR-m, X-SIR | Aya-Expanse-8B / Aya-Expanse-8B | 5 languages |
| Qwen2.5-7B-Instruct | FLORES (same outputs) | KGW, Unigram, SIR-m, X-SIR | NLLB-200 1.3B / NLLB-200 600M | 4 languages (no Hinglish) |
| Qwen2.5-14B-Instruct | GLUECoS, LinCE | KGW | Qwen 14B / Qwen 14B | 5 and 21 languages |

**Replicates (in progress).** Every run in the table is repeated three times, and section 6 will report the mean ± sd over the three. Each replicate changes both the sampling seed and the watermark key:

| replicate | sampling seed | KGW / Unigram hash key | X-SIR cluster→slot seed | SIR-m token→slot seed |
|---|---|---|---|---|
| 0 (the original run) | 42 | 15485863 | MarkLLM default (0)* | 1 |
| 1 | 43 | 32452843 | 100 | 101 |
| 2 | 44 | 49979687 | 200 | 201 |

- **What a new key changes.** New KGW and Unigram green lists, and a new random assignment of X-SIR clusters and SIR-m tokens to the 300 slots. The X-SIR clusters themselves, which come from the dictionary graph, stay the same.
- **How to run it.** `experiments/make_replicate.py <r>` writes the configs to `configs/rep<r>/`, and `experiments/run_replicate.sh <r>` submits the full pipeline with output suffix `_r<r>`. `experiments/replicates.py score <r>` rescores and computes the metrics, and `replicates.py summarize` averages them into `results/replicates/summary.md`.
- **\*A reproducibility caveat for replicate 0.** MarkLLM orders same-size clusters by Python set iteration, which depends on `PYTHONHASHSEED`. Rebuilding replicate 0's mapping today therefore gives a different slot assignment (only 21% of ids keep their slot). Replicate 0 results use the saved mapping file. Replicates 1 and 2 pin `PYTHONHASHSEED`, so their mappings can be rebuilt exactly.

**Software and compute.**
- Watermarking uses MarkLLM (commit `0a4fe8c`), wrapped by `qwen_watermark.py`.
- All generation, translation and KGW scoring ran on single NVIDIA L40S GPUs through Slurm, in fp16.
- One FLORES generation run (200 articles × 3 languages, plus 4 attacks) takes about 3 hours on 7B. Its STEAM run takes about 3–3.7 hours.

### 5.2 Watermarks

| method | how the bias is chosen | settings |
|---|---|---|
| **KGW** (Kirchenbauer et al. 2023) | At each step, the previous token id (times the hash key) seeds a random permutation of the vocabulary. The first γ·\|V\| ids are "green", and δ is added to their logits. | γ 0.5, δ 2.0, hash key 15485863, context width (prefix) 1, `f_scheme` time, left window |
| **Unigram** (Zhao et al. 2023) | One fixed green list (γ·\|V\| ids from the key) at every position, independent of context. | γ 0.5, δ 2.0, key 15485863 |
| **SIR-m** (SIR with a random mapping) | Every 10 generated tokens, the text so far is embedded with `paraphrase-multilingual-mpnet-base-v2` (768-d). X-SIR's released transform network maps the embedding to 300 bias values. Each vocabulary id is assigned to one of the 300 slots at random, and δ × its slot's value is added to its logit. | δ 1.0, chunk 10, 300 slots |
| **X-SIR** (He et al. 2024) | As SIR-m, but ids that are dictionary translations of each other share a slot (a "semantic cluster"). A translated word then receives the same bias as the original. | δ 1.0, chunk 10, 300 slots, Qwen cluster mapping (below) |

**Detection.**
- **KGW and Unigram.** Re-derive the green list at each scored position and count the green tokens g among the n scored tokens. KGW scores all tokens except the first (prefix 1). The test statistic is z = (g − γn) / √(nγ(1−γ)), and a text is flagged at z > 4.
- **X-SIR and SIR-m.** Recompute the embedding every 10 tokens and average the slot value of each chosen token. The first chunk is context only. MarkLLM flags a mean above 0.2.
- **No model weights are needed.** Detection needs only the generator's tokenizer, the key and the vocabulary size, plus the embedding and transform models for X-SIR and SIR-m.

**Implementation details that matter for reproduction:**
- **KGW green lists depend on device and vocabulary size.** MarkLLM draws them with `torch.randperm` on the model's device, so CPU and CUDA give different lists. Vocabulary sizes also differ: 151,936 ids for 1.5B against 152,064 for 7B and 14B.
  - All runs generate and detect on CUDA, so 7B and 14B share green lists.
  - Unigram's list is device-independent: rescoring the GPU outputs on CPU reproduces every stored z to within 0.0005.
- **X-SIR needed a new cluster mapping for Qwen** (`experiments/xsir_qwen_mapping.py`).
  - The released mapping is built for SentencePiece vocabularies, which don't match Qwen's byte-level BPE.
  - The MUSE bilingual dictionaries (de, fr, ja, zh, es and hi, each ↔ en) were re-encoded with the Qwen tokenizer, keeping pairs where both words are single Qwen tokens. Clusters are built by MarkLLM's `generate_semantic_mappings`: connected components of the translation graph, split with Louvain community detection when larger than 250 tokens.
  - This gives 165,839 token pairs, 6,099 multi-token clusters, and 25% of the vocabulary covered. Each cluster, and each remaining singleton id, is assigned one random slot in 0–299. SIR-m's random assignment uses `random.seed(1)`.
  - **Hindi barely takes part.** Devanagari words split into 4–6 Qwen tokens, so only 398 en↔hi pairs survive, against about 22k en↔es. Romanized Hinglish has no dictionary at all.
  - SIR-m uses the identical pipeline with an empty dictionary, so every id is a singleton. The SIR-m/X-SIR difference therefore isolates the clusters.

### 5.3 Generation

Each prompt is a single user turn in Qwen's chat template, and the watermark's logits processor is active. Sampling uses temperature 0.8, top-p 0.95, top-k 20 and torch seed 42, with 180 to 220 new tokens. Every prompt language gets its own generation per snippet.

| data | condition | prompt (the human snippet is inserted at `{}`) |
|---|---|---|
| GLUECoS | `wm_hi` | "Continue this conversation about a movie. Reply as the next speaker in Hinglish (romanized Hindi mixed with English, like the messages below).\n\n{Hinglish snippet}" |
| GLUECoS | `wm_en` | "Continue this conversation about a movie. Reply as the next speaker in English.\n\n{English snippet}" |
| LinCE | `wm_cs` | "Here are some tweets written in a mix of English and Spanish.\n\n{tweets}\n\nWrite a new thread of tweets in the same mixed English-Spanish style (Spanglish), switching between the two languages within sentences." |
| LinCE | `wm_en`, `wm_es` | same context, then "Write a new thread of tweets on similar topics, entirely in English." / "… entirely in Spanish." |
| FLORES | `wm_en`, `wm_es`, `wm_hi` | "Here is a short article.\n\n{article in that language}\n\nWrite a new short article on a related topic, entirely in {English \| Spanish \| Hindi (written in Devanagari script)}." |

**Language identification** (`experiments/langcheck.py`) is used to label outputs and to choose the calibration language of each text. It is heuristic:
- **Devanagari:** more than a quarter of the characters are in U+0900–U+097F.
- **Hinglish:** at least 10% of the words are romanized-Hindi function words (46 words: *hai, nahi, kya, yaar, …*). Otherwise a GLUECoS text is labelled English.
- **English / Spanish / code-switched:** count hits from 36 unambiguous English and 38 unambiguous Spanish function words. The text is labelled English if Spanish makes up less than 15% of the hits, Spanish if more than 85%, and code-switched in between.

### 5.4 Translation attack

**Qwen translator (sections 6.1–6.6).** The generating model itself, with the watermark off, gets one user turn:

> "Translate the following text into {English | Spanish | Hinglish (romanized Hindi mixed with English, written in Latin script) | Hindi (written in Devanagari script)}. Output only the translation.\n\n{text}"

Sampling is the same as in generation, with no minimum length.

| data | attacks | token budget |
|---|---|---|
| GLUECoS | `wm_hi→en` (Hinglish → English), `wm_en→hi` (English → Hinglish) | 330 (1.5 × 220) |
| LinCE | `wm_cs→en` (Spanglish → English), `wm_cs→es` (Spanglish → Spanish) | 330 |
| FLORES | `wm_es→en`, `wm_hi→en`, `wm_en→es`, `wm_en→hi` | 1.5×, 2× and 6× of 220 for English, Spanish and Hindi targets (330, 440, 1,320) |

The FLORES budgets follow Qwen's tokenization: Spanish needs about 1.5 times as many tokens as English, and Devanagari Hindi about one token per character. They were set after a smoke test showed truncation at smaller caps.

**NLLB translator (section 6.7; `experiments/nllb_pipeline.py`).** The same FLORES watermarked outputs are attacked again by a dedicated MT model, with nothing regenerated.
- **Attacker:** NLLB-200 distilled 1.3B. **Defender (back-translation):** NLLB-200 distilled 600M, the local translator the paper tests in its App. C.5. Using different models for the two roles mirrors the paper's Google Translate attacker and NLLB defender.
- **Sentence-level translation.** NLLB is trained on sentences, so each text is split into paragraphs at newlines, then into sentences after `.`, `!`, `?` or the Hindi danda `।`. Sentences are translated in length-sorted batches of 64 and rejoined in the original layout.
- **Decoding:** beam search with 4 beams in fp16. Inputs are capped at 400 NLLB tokens, and outputs at 2 × input length + 20.
- **Language codes:** `eng_Latn`, `spa_Latn`, `hin_Deva` and `tur_Latn`.
- **Caching.** Translations are cached per sentence in `results/nllb_cache/`, so human texts shared by the four watermark runs are translated once and reruns resume.
- **Same-language pairs.** A text already in the target language is used as its own back-translation.

**Aya translator (code-switched data; `experiments/llm_translate.py`).** NLLB cannot read or write romanized Hinglish, so the GLUECoS and LinCE 7B outputs of all four watermarks are attacked and back-translated again by a different instruction-tuned LLM, **Aya-Expanse-8B** (`CohereLabs/aya-expanse-8b`, Cohere 2024). This separates the translator from the generator without changing anything else.
- **Same inputs and prompts as the Qwen runs.** No text is regenerated. The attack prompts are those of the table above, the back-translation prompt is the STEAM prompt of 5.5, and the pool is the default 5 languages.
- **Decoding:** fp16, Aya's chat template, left-padded batches of 32. The attack is sampled (temperature 0.8, top-p 0.95, top-k 20, torch seed 42, or the replicate's seed) with a 600-token budget. Back-translation is greedy with a 1,000-token budget. Aya spends about 0.7 tokens per Devanagari character, against about 1 for Qwen, so these budgets are not binding.
- **Script constraint for Hinglish.** Asked for "romanized Hindi mixed with English", Aya still answers in Devanagari: in a 3-snippet pilot, every English→Hinglish attack and 19 of 21 Hinglish back-translations were Devanagari. For Latin-script targets (Hinglish), generation therefore suppresses all 935 byte-level vocabulary entries that encode part of a Devanagari character (UTF-8 lead bytes `E0 A4` / `E0 A5`, or a bare trailing `E0`). With this constraint, every output in the pilot was romanized.
- **Human texts are back-translated once per job** and shared by the two watermark runs in it; identical texts are translated once.

**Near-copies.** A translation whose `difflib` character similarity to its source is ≥ 0.5 counts as a near-copy. The model has mostly kept the input, so the watermark survives trivially.
- All attack results are reported on **changed** outputs, those below 0.5 similarity.
- On FLORES, 199–200 of 200 outputs changed under both translators.

### 5.5 STEAM-style back-translation

Following STEAM (Mohamed & Gubri 2025), the defender does not know the attack. It translates each suspect text into several candidate languages and keeps the highest calibrated score.
- **Who is back-translated:** every attacked text, and every human text, whose back-translations form the null distribution.
- **Translator (`experiments/steam.py`):** the same model with the watermark off and greedy decoding, prompted "Translate the following text into {language}. Output only the translation.\n\n{text}", in batches of 32 (16 for 14B).
- **Token cap:** 400 new tokens for GLUECoS and LinCE, and 1,400 for FLORES. The 400 cap truncated 56–82% of Devanagari back-translations (section 7). At 1,400, about 4% hit the cap.
- **Default pool (5 languages):** English, Spanish, Hindi (Devanagari), Hinglish (romanized), and a decoy that is never a source language.
  - The decoy measures how much taking a max over unrelated languages inflates scores.
  - It was first French, then Turkish, which is unrelated to Romance, Germanic or Indo-Aryan, written in Latin script and supported by Qwen.
- **NLLB pool (4 languages):** English, Spanish, Hindi (Devanagari) and Turkish. NLLB cannot write romanized Hinglish.
- **Wide pool (14B only, 21 languages):** the 5 above plus fr, pt, it, de, ur (Perso-Arabic), Roman Urdu, mr, bn, ru, zh, ja, ko, ar, id, vi and sw. These are relatives of the source languages, other scripts and low-resource languages.
- **The pool is small enough to evaluate exhaustively,** so STEAM's Bayesian optimisation over 126 languages is not needed.

### 5.6 Repetition-robust scoring

Greedy back-translations sometimes fall into loops, such as "Ne oldu? Ne oldu? …" or "जजजजजा". Standard KGW counts every position, so one green pair repeated 200 times counts as 200 independent tests, and a human text can reach z = 19. `experiments/rescore_unique.py` therefore rescores every text, watermarked, human, attacked and back-translated alike.
- **KGW:** each distinct (previous token, token) pair counts once, the repeated-n-gram rule of Kirchenbauer et al.'s "On the Reliability of Watermarks" (2023). With n_u distinct pairs, g_u of them green, z = (g_u − γn_u) / √(n_uγ(1−γ)).
- **Unigram:** green status depends on the token alone, so each distinct token counts once.
- **How it is computed.** Green lists come from MarkLLM's own `get_greenlist_ids` on the generation device. As a check, the all-position z is recomputed and compared with the stored value; the largest difference was ≤ 0.0005 on every run.
- **Where it is used.** All KGW and Unigram results from section 6.4 onwards use these copies (`results/unique/`). X-SIR and SIR-m scores are means of embedding-dependent values and are not rescored.

### 5.7 Calibration and metrics (`experiments/metrics.py`)

**Language-calibrated z_ℓ (paper Eq. 1).** The green fraction of unwatermarked text differs from the nominal γ by language. For example, γ_en was 0.544 on GLUECoS chat and 0.48 on FLORES. So each text is scored against a null for its language:
- **KGW and Unigram.** γ_ℓ is the pooled green fraction over the even-snippet human texts of language ℓ, and z_ℓ = (g − γ_ℓn) / √(nγ_ℓ(1−γ_ℓ)). Green counts are recovered exactly from the stored z and n.
- **X-SIR and SIR-m (`--family mean`).** The score is S = Σ (slot values) over m scored tokens. From the calibration texts, μ_ℓ = ΣS / Σm and σ²_ℓ = Σ(S − μ_ℓm)² / Σm, and z_ℓ = (S − μ_ℓm) / √(mσ²_ℓ).
  - This assumes Var(S) grows linearly with m. It doesn't when all tokens share one embedding-derived bias, which is why long back-translations fatten the null (section 6.7).
- **The language of an output** comes from the heuristic in section 5.3. A language with no human text (for example Spanish outputs in the GLUECoS run) falls back to the pooled calibration.
- **For back-translation languages,** γ_ℓ (or μ_ℓ, σ²_ℓ) is measured on the back-translations into ℓ of the even-snippet human texts. That calibrates against unwatermarked model output in ℓ, under the same translator.

**Metrics.**
- **AUC:** Mann-Whitney AUC (ties count ½) of a condition's scores against the held-out human negatives, with a 95% CI from 1,000 bootstrap resamples of both sets.
- **TPR@1%:** the fraction of positives above the (k+1)-th highest negative score, where k = ⌊0.01 × negatives⌋. That is 1 allowed false positive out of 196 for the code-switched data, and 3 out of 300 for FLORES, so the threshold rests on the top few human scores.
- **TPR at z > 4:** recall at the fixed detector threshold, reported for untranslated text.

**STEAM statistic.**
- Each text's score is s_max = max(z_ℓ of the raw text, z_ℓ of each back-translation in the pool).
- **τ\*** is the threshold at which 1% of held-out human texts' s_max values are exceeded, computed in the same way as TPR@1%. It replaces the single-test 2.33, which a max over several languages exceeds by chance far more than 1% of the time.
- Results report the AUC of s_max against the human s_max values, and TPR@τ*.

**Held-out language selection.** The watermark owner knows which language they generated in, so a single well-chosen back-translation language is a realistic alternative to the max over all languages.
1. For each attack, rank pool languages by the AUC of their back-translation z_ℓ on **even** snippets against the even-snippet human texts.
2. Take the top k (k = 1 or 3).
3. Score max(raw, chosen languages) on **odd** snippets against the held-out humans, with τ* recomputed for that k-language max.

This uses knowledge of the attack type, so it is an upper-bound-like variant of STEAM's per-text search rather than a replacement for it.

### 5.8 Hyperparameters at a glance

| component | parameter | value |
|---|---|---|
| generator | models | Qwen2.5-{1.5B, 7B, 14B}-Instruct, fp16, chat template, one user turn |
| generator | sampling | temperature 0.8, top-p 0.95, top-k 20, torch seed 42 (replicates: 43, 44) |
| generator | length | 180–220 new tokens (min / max) |
| KGW | γ, δ, key, context | 0.5, 2.0, 15485863 (replicates: 32452843, 49979687), 1 previous token (`f_scheme` time, left window) |
| KGW, Unigram | detector threshold | z > 4 |
| Unigram | γ, δ, key | 0.5, 2.0, 15485863 |
| X-SIR, SIR-m | δ, chunk, slots | 1.0, 10 tokens, 300 |
| X-SIR, SIR-m | embedder, transform | `paraphrase-multilingual-mpnet-base-v2` (768-d); X-SIR `transform_model_x-sbert_10K.pth` |
| X-SIR, SIR-m | detector threshold | mean slot value > 0.2 |
| X-SIR mapping | dictionaries, cluster cap | MUSE de, fr, ja, zh, es, hi ↔ en (single-token pairs); Louvain split above 250 tokens |
| Qwen attack | decoding, budget | as generator (sampled), 330 tokens; FLORES 330 / 440 / 1,320 for en / es / hi targets |
| Qwen back-translation | decoding, budget, batch | greedy; 400 tokens (1,400 for FLORES); 32 per batch (16 for 14B) |
| NLLB attack | model, decoding | `facebook/nllb-200-distilled-1.3B`, beam 4, fp16 |
| NLLB back-translation | model, decoding | `facebook/nllb-200-distilled-600M`, beam 4, fp16 |
| Aya attack | model, decoding, budget | `CohereLabs/aya-expanse-8b` fp16, sampled as generator, 600 tokens; Devanagari tokens suppressed for Hinglish targets |
| Aya back-translation | decoding, budget, batch | greedy, 1,000 tokens, 32 per batch; Devanagari suppressed for Hinglish |
| NLLB | segmentation, limits | sentences split on `. ! ? ।` within paragraphs; batch 64 sentences; input ≤ 400 tokens; output ≤ 2 × input + 20 |
| STEAM pools | languages | default: en, es, hi-deva, Hinglish, Turkish decoy; NLLB: en, es, hi-deva, tr; wide (14B): + fr, pt, it, de, ur, ur-roman, mr, bn, ru, zh, ja, ko, ar, id, vi, sw |
| near-copy rule | similarity | `difflib.SequenceMatcher` ratio ≥ 0.5 to the source |
| language ID | thresholds | Devanagari > 25% of characters; Hinglish ≥ 10% Hindi function words; Spanish share < 0.15 → en, > 0.85 → es |
| metrics | negatives, CI | odd snippets (196 code-switched, 300 FLORES); bootstrap 1,000 resamples, 95% percentile CI, seed 0 |
| metrics | operating point | 1% FPR: threshold = (⌊0.01·N⌋+1)-th highest negative score |
| held-out selection | k | 1 and 3 languages, ranked on even snippets |

## 6. Results

### 6.1 Does the model write what was asked?

| | 1.5B | 7B | 14B |
|---|---|---|---|
| Hinglish prompt → real Hinglish | 110/141 | 132/141 | 135/141 |
| Spanglish prompt → real code-switching | 6/112 | 25/112 | 49/112 |
| English→"Hinglish" attack left as an English near-copy | 49/141 | 76/141 | 23/141 |
| English→"Hinglish" attack really Hinglish | 9/141 | 43/141 | 109/141 |
| English→"Hinglish" attack in Devanagari | 65/141 | 2/141 | 1/141 |

- The small model mostly answers Spanglish prompts in plain Spanish.
- Its "Hinglish" translations are usually Devanagari text unrelated to the source.
- Larger models follow mixed-language instructions far better. That makes the 14B results the most valid test of code-switching.

### 6.2 Detection of untranslated text (KGW)

| | 1.5B | 7B | 14B |
|---|---|---|---|
| Hinglish output: mean z, flagged at z > 4 | 10.8, 141/141 | 7.7, 140/141 | 6.6, 138/141 |
| English output: mean z, flagged at z > 4 | 7.9, 141/141 | 5.7, 124/141 | 5.2, 110/141 |
| Spanglish-prompted output: mean z, flagged at z > 4 | 8.5, 112/112 | 6.5, 107/112 | 6.4, 106/112 |
| AUC, all conditions | 1.000 | 0.995–1.000 | 0.993–1.000 |
| human texts flagged | 0/394 | 0/394 | 0/394 |

- **Code-switched text is detected at least as well as monolingual text.** Real Hinglish (1.5B: mean z 11.2) scores above English (7.9) at the same length. This is probably because romanized Hinglish has higher token entropy, so δ shifts more choices.
- **The watermark weakens as the model grows,** because larger models are more confident and δ = 2 moves fewer tokens. AUC stays at about 1, but recall at the fixed z > 4 falls to 78% for 14B English.

### 6.3 Translation attack (KGW)

Outputs that actually changed; raw-z AUC / TPR@1%:

| attack | 1.5B | 7B | 14B |
|---|---|---|---|
| Hinglish → English | 0.66 / 7% (n = 133) | 0.66 / 8% (n = 123) | 0.64 / 4% (n = 135) |
| English → Hinglish | 0.63 / 4% (n = 92) | 0.73 / 17% (n = 65) | 0.62 / 6% (n = 118) |
| Spanglish → English | 0.74 / 5% (n = 111) | 0.50 / 3% (n = 95) | 0.62 / 6% (n = 103) |
| Spanglish → Spanish | 0.88 / 50% (n = 24) | 0.88 / 40% (n = 15) | 0.73 / 24% (n = 25) |

- **Real translation leaves a weak, above-chance signal.** Almost nothing is caught at 1% FPR. This matches the paper's KGW baseline.
- **Near-copies keep the watermark** (AUC ≈ 1.0). The apparent differences between sizes come mostly from how often each model copies instead of translating.
- **Spanish → Spanish paraphrasing leaves the most signal,** since many tokens survive.
- **Language calibration helps only when γ_ℓ is measured on similar text.**
  - At 1.5B it raised AUC for attacks into English by about 0.05.
  - At 7B, human English *chat* (γ_en 0.544) was a poor null for translated *tweets*, and calibrated AUC fell to 0.33.

### 6.4 STEAM back-translation (KGW)

**Problem: repetition inflates the null.**
- With standard scoring, a few back-translations of human text fall into greedy loops ("Ne oldu? Ne oldu? …", "Muahahaha…", "जजजजजा"). These reach z = 8–19, because one green token pair repeated 200 times counts as 200 tests.
- **The Turkish decoy made this visible.** It "won" as often as the real candidates on the Hindi attacks, and the threshold doubled from 5.2 (French decoy) to 10.5.
- τ* was about 10 for 1.5B and 7B. The 14B value of 2.9 was luck: all of its loops fell in the calibration half.

**Fix: count each unique (previous token, token) pair once.**

| | 1.5B | 7B | 14B |
|---|---|---|---|
| τ\*, all positions → unique pairs | 10.47 → **3.18** | 9.91 → **2.82** | 2.91 → **2.90** |
| null-max FPR at the naive z = 2.33 | 15.3% → 5.1% | 10.7% → 4.1% | 6.6% → 3.6% |

- With unique pairs, τ* no longer depends on the calibration split.
- Untranslated detection is unchanged (AUC 0.995–1.000).

**STEAM results with unique pairs.** Changed outputs; AUC of the max over raw text + 5 languages, and TPR@τ*:

| attack | 1.5B | 7B | 14B | best single back-translation language |
|---|---|---|---|---|
| Spanglish → English | 0.92, **46%** | 0.90, **42%** | 0.89, **39%** | Spanish: 0.93 / 0.96 / 0.94 |
| Spanglish → Spanish | 0.81, 46% | 0.92, 67% | 0.76, 28% | |
| Hinglish → English | 0.67, 5% | 0.64, 4% | 0.70, 7% | Hinglish: 0.58 / 0.73 / 0.79 |
| English → Hinglish | 0.62, 5% | 0.73, 19% | 0.70, 14% | English: 0.64 / 0.75 / 0.75 |

- **Spanish comes back; Hindi only partly.**
  - Translating Spanglish into English drops raw TPR@1% to 2–10%. Back-translation recovers 39–46% at 1% FPR, a gain of the same order as the paper's KGW + STEAM results.
  - Hindi recovery grows with translator quality, but stays weak at 1% FPR. To recover a token pair, the back-translation has to land on the same wording the generator chose, and Qwen rarely reproduces romanized Hinglish wording.

**Wider pool: 21 languages (14B).**

| attack | AUC of max, 5 → 21 languages | TPR@τ*, 5 → 21 | top single languages (AUC) |
|---|---|---|---|
| Spanglish → English | 0.89 → 0.86 | 39% → 34% | **es 0.94**, pt 0.68, it 0.66 |
| Spanglish → Spanish | 0.76 → 0.70 | 28% → 28% | es 0.72, ja 0.67, ru 0.66 |
| Hinglish → English | 0.70 → 0.67 | 7% → 7% | **hinglish 0.79**, ur-roman 0.71, tr 0.62 |
| English → Hinglish | 0.70 → 0.67 | 14% → 9% | **en 0.75**, hinglish 0.70, ur-roman 0.63 |

- **Every extra unrelated language adds null mass and almost no signal.** τ* rises from 2.90 to 3.12. At the naive 2.33, the null max now flags 16.8% of human texts.
- **The best candidate is the language the text was in before the attack. Related languages help only when they share its script and vocabulary.** These are mean AUCs for each single language over the three seeds, on changed outputs (the table above is seed 42).
  - The pre-attack language is best on average in every direction. It is also best in 11 of the 12 direction–seed pairs; the exception is Spanglish → Spanish (13–18 texts), where English wins in seed 44.
  - **Spanglish → English:** Spanish 0.94, then Portuguese 0.73 and Italian 0.67. French reaches only 0.57.
  - **Hinglish → English:** Hinglish 0.69, then romanized Urdu 0.65 (nearly the same spoken language, in the same Latin script). Hindi in Devanagari, the same language in another script, reaches 0.54, as does Urdu in Perso-Arabic script; no better than unrelated languages.
  - **English → Hinglish:** English 0.78. Its relatives German (0.52) and French (0.48) are at chance, and no other language exceeds 0.61.
  - Back-translation recovers KGW only when it reproduces the generator's token pairs, so a shared script and shared words matter, not language family.
  - **This differs from STEAM's premise.** STEAM's Bayesian search over 126 languages assumes typologically similar languages score alike. Mohamed & Gubri (2025, their Table 4) report AUC 0.96–0.97 with the source language removed from the pool, crediting "linguistically similar languages". Our best substitutes reach 0.61–0.73. Their setting differs (Aya-23 8B, English sources, 20 of 126 languages evaluated, no exclusion of near-copies), so the cause of the gap is untested.
- **Choosing one language on held-out snippets beats the max.** Spanglish→English back into Spanish reaches AUC 0.94 and 57% TPR, against 0.86 / 34% for the 21-language max. The watermark owner knows the generation language, so this choice is realistic.

### 6.5 Watermarking methods compared (7B)

The same pipeline and 5-language STEAM pool were used for all methods. KGW and Unigram use unique-unit scoring. All figures are calibrated (z_ℓ). Cells are AUC / TPR@1%.

**Untranslated:**

| output | KGW | Unigram | SIR-m | X-SIR |
|---|---|---|---|---|
| Hinglish | 1.000 / 99% | 0.999 / 99% | 0.981 / 94% | 0.995 / 91% |
| English (GLUECoS) | 0.999 / 97% | 0.998 / 94% | 0.983 / 79% | 0.930 / 46% |
| Spanglish | 1.000 / 100% | 1.000 / 99% | 0.995 / 88% | 0.981 / 75% |
| English (LinCE) | 0.995 / 92% | 0.981 / 74% | 0.996 / 92% | 0.948 / 59% |
| Spanish | 1.000 / 100% | 0.997 / 99% | 0.994 / 85% | 0.953 / 59% |

**Translation attack, changed outputs:**

| attack | KGW | Unigram | SIR-m | X-SIR |
|---|---|---|---|---|
| Hinglish → English | 0.63 / 2% | **0.85** / 19% | **0.85** / 29% | 0.81 / 20% |
| English → Hinglish | 0.69 / 14% | 0.73 / 14% | 0.55 / 6% | **0.82** / 15% |
| Spanglish → English | 0.47 / 2% | 0.54 / 4% | **0.88** / 28% | 0.86 / 27% |
| Spanglish → Spanish | **0.93** / 40% | 0.92 / 53% | 0.85 / 36% | 0.89 / 25% |

**STEAM, changed outputs.** Rows marked "max" give the AUC of the max over 5 languages, then TPR@τ*. The last two rows show the language chosen on even snippets, evaluated on odd snippets.

| | KGW | Unigram | SIR-m | X-SIR |
|---|---|---|---|---|
| τ* | 2.82 | 2.36 | 3.81 | 3.47 |
| Hinglish → English, max | 0.64 / 4% | 0.79 / 16% | **0.81** / 9% | 0.77 / 9% |
| Spanglish → English, max | 0.91 / 42% | 0.84 / 34% | **0.93** / 22% | 0.89 / 14% |
| Spanglish → English, one chosen language | es 0.93 / **56%** | es 0.90 / 44% | es **0.95** / 53% | es 0.90 / 34% |
| Hinglish → English, one chosen language | hinglish 0.72 / 2% | en 0.79 / 9% | en **0.83 / 27%** | en 0.79 / 14% |

- **There is a trade-off between untranslated detection and robustness to translation.**
  - KGW and Unigram catch nearly all untranslated text.
  - The embedding-seeded methods keep AUC 0.81–0.88 after translation, where KGW falls to chance on Spanglish→English.
  - But their recall at 1% FPR stays at or below 29%. The bias nudges every token slightly, so about 200 tokens give only partial separation.
- **The robustness comes from the sentence embedding, not the clusters.** SIR-m, with no dictionary, matches or beats X-SIR on both translations into English. A translation has about the same embedding, and therefore the same bias vector.
  - The one exception is English → Hinglish (0.82 against 0.55, non-overlapping CIs). A possible reason is that the clusters link English synonyms through pivot languages (film/movie via *película*). This was not tested.
- **Unigram survives Hinglish → English but not Spanglish → English.** English words carried over from the Hinglish text keep their colour under a fixed green list. Spanglish outputs are mostly Spanish, so little carries over.
- **The STEAM max combines poorly with semantic scores.** Human back-translations score with heavier tails, so τ* is 3.5–3.8 and the naive 2.33 gives 5–8% FPR. Choosing a single language avoids this. SIR-m with es matches KGW's best Spanglish result, and SIR-m with en is the best Hinglish → English detector found.
- **Generation quality is comparable across methods.**
  - Repetition loops: 7, 10, 9 and 2 per 282 GLUECoS outputs for KGW, Unigram, X-SIR and SIR-m.
  - Length: 204–215 tokens.
  - Real code-switching: 130–137/141 Hinglish and 15–25/112 Spanglish.

### 6.6 Monolingual control: FLORES-200 Spanish and Hindi (7B)

Do the code-switched results above reflect code-switching, or would plain Spanish and Hindi behave the same? The same pipeline was run on FLORES-200 (section 4), with all four watermarks on Qwen2.5-7B.
- Outputs follow the prompt: 199–200/200 per language and method are in the requested language, at 219–220 tokens.
- Almost every translation really changes the text (199–200/200 "changed"), and 98–100% land in the target language. However, 0–6% per direction drift partly into Chinese (more than 20 CJK characters), which the language heuristic doesn't flag.
- Untranslated KGW detection on raw z, for comparison with section 6.2: English and Spanish AUC 1.000, Hindi (Devanagari) 0.963. KGW and Unigram use unique-unit scoring, and all tables below are calibrated z_ℓ against 300 held-out human articles (100 per language). Cells are AUC / TPR@1%.

**Untranslated:**

| output | KGW | Unigram | SIR-m | X-SIR |
|---|---|---|---|---|
| English | 1.000 / 99% | 0.998 / 93% | 0.849 / 39% | 0.858 / 38% |
| Spanish | 1.000 / 99% | 0.979 / 67% | 0.949 / 56% | 0.844 / 30% |
| Hindi (Devanagari) | 0.952 / 64% | 0.845 / 2% | 0.782 / 9% | 0.779 / 6% |

**Translation attack, changed outputs:**

| attack | KGW | Unigram | SIR-m | X-SIR |
|---|---|---|---|---|
| Spanish → English | 0.55 / 3% | 0.59 / 1% | 0.51 / 0% | **0.69** / 6% |
| Hindi → English | 0.50 / 2% | 0.56 / 2% | 0.41 / 1% | 0.51 / 0% |
| English → Spanish | 0.53 / 2% | 0.34 / 0% | 0.56 / 3% | **0.63** / 12% |
| English → Hindi | 0.41 / 0% | 0.38 / 0% | 0.41 / 8% | 0.42 / 3% |

**STEAM, changed outputs.** "max" rows give the AUC of the max over raw text plus 5 back-translation languages (en, es, hi-deva, Hinglish, Turkish decoy), then TPR@τ*. "chosen" rows pick one language on even articles and evaluate it on odd ones (n = 100).

| | KGW | Unigram | SIR-m | X-SIR |
|---|---|---|---|---|
| τ* | 2.73 | 2.71 | 2.92 | 2.61 |
| Spanish → English, max | **0.87 / 42%** | 0.74 / 11% | 0.76 / 7% | 0.73 / 10% |
| Hindi → English, max | 0.57 / 5% | 0.59 / 2% | 0.43 / 0% | 0.46 / 0% |
| English → Spanish, max | **0.95 / 66%** | 0.90 / 39% | 0.71 / 4% | 0.78 / 20% |
| English → Hindi, max | 0.61 / 6% | 0.65 / 3% | 0.64 / 4% | **0.75** / 9% |
| Spanish → English, chosen | es **0.93 / 41%** | es 0.86 / 17% | es 0.81 / 19% | es 0.73 / 13% |
| Hindi → English, chosen | hi-deva 0.63 / 6% | hi-deva **0.69** / 4% | hi-deva 0.51 / 0% | hi-deva 0.54 / 0% |
| English → Spanish, chosen | en **0.97 / 64%** | en 0.94 / 45% | en 0.77 / 19% | en 0.76 / 17% |
| English → Hindi, chosen | en 0.68 / 7% | en 0.68 / 5% | Hinglish 0.58 / 8% | en **0.77** / 9% |

- **Monolingual translation erases every watermark.** KGW falls to chance (0.41–0.55) in all four directions, as it did for Spanglish → English (0.47). Monolingual text is not easier to protect than code-switched text.
- **The semantic watermarks' translation robustness doesn't carry over.** On code-switched data, SIR-m and X-SIR kept AUC 0.81–0.88 after translation. Here SIR-m is at chance, and X-SIR keeps only 0.63–0.69 on the Spanish pair.
  - Part of the cause is a weaker starting point: untranslated SIR-m/X-SIR detection is only 0.78–0.95 AUC on FLORES articles, against 0.93–1.00 on chat and tweets.
  - Part may be that the code-switched numbers were flattered by a **domain mismatch**. There, the human negatives were short chat lines and tweets, while the positives were generated text. Here the negatives are news articles like the outputs. This is a hypothesis, not yet tested.
  - X-SIR beating SIR-m on Spanish (0.69 against 0.51) fits the clusters doing real work where the dictionary is large (about 22k en↔es pairs). There are only 398 en↔hi pairs, and X-SIR shows no gain on Hindi.
- **Back-translation into the source language recovers Spanish as well as it did Spanglish.**
  - With KGW, Spanish → English → Spanish reaches 0.93 / 41%, against 0.93 / 56% for Spanglish (section 6.5).
  - English → Spanish → English is the strongest case: 0.97 / 64%.
  - KGW is again the best base watermark for STEAM. In the max statistic, it and Unigram combine well; the semantic scores do not.
- **Hindi stays hard, in either script.**
  - Hindi → English → Hindi gives at most 0.63–0.69 AUC and ≤ 6% TPR, with untruncated back-translations. This is no better than romanized Hinglish (0.72 / 2%), so the earlier weak Hindi recovery was not just truncation or romanization.
  - English → Hindi → English is also weak (0.68 / 7%), while English → Spanish → English is 0.97. The round trip through Hindi loses most of the original English wording.
- **Devanagari weakens the watermark before any attack.** A 220-token Hindi output is about 100 words, since Qwen spends about one token per character. It also contains only 62 distinct tokens, against about 146 for English and Spanish, so a word-piece repeats many times.
  - Unique-token Unigram scoring therefore has less than half the evidence, and Hindi TPR is 2%.
  - KGW's unique pairs fare better, at 64%, but still below 99% for the Latin-script languages.
  - The earlier Hinglish results were *higher* than English (section 6.2), because romanized Hindi tokenizes like English. The script, not the language, drives this.
- **The null is well behaved on FLORES.**
  - No human article reaches z > 4 under any method.
  - The STEAM τ* is 2.6–2.9 for all four methods, compared with 2.4–3.8 on the code-switched data.
  - Only about 4% of hi-deva back-translations hit the 1,400-token cap.

### 6.7 A separate translator: NLLB-200 (FLORES, 7B)

Sections 6.3–6.6 use Qwen itself as attacker and back-translator. Here the same FLORES watermarked outputs are attacked by NLLB-200 1.3B and back-translated by NLLB-200 600M (setup in section 5.4). The translations are faithful and complete: every attacked text changed, and no back-translations were truncated.

Changed outputs, calibrated z_ℓ; AUC / TPR. "Chosen" picks one back-translation language on even articles and evaluates it on odd ones (n = 100), with TPR@τ*. The Qwen column repeats the matching section 6.6 result.

**Translation attack (AUC / TPR@1%):**

| attack | KGW | Unigram | SIR-m | X-SIR | KGW, Qwen translator |
|---|---|---|---|---|---|
| Spanish → English | 0.56 / 2% | 0.61 / 2% | 0.52 / 1% | **0.70** / 8% | 0.55 / 3% |
| Hindi → English | 0.54 / 3% | 0.52 / 2% | 0.41 / 2% | 0.52 / 3% | 0.50 / 2% |
| English → Spanish | 0.50 / 2% | 0.35 / 0% | 0.52 / 3% | **0.59** / 13% | 0.53 / 2% |
| English → Hindi | 0.36 / 0% | 0.36 / 0% | 0.49 / 12% | 0.53 / 7% | 0.41 / 0% |

**STEAM, one chosen language (AUC / TPR@τ*):**

| attack | KGW | Unigram | SIR-m | X-SIR | KGW, Qwen translator |
|---|---|---|---|---|---|
| τ* | 2.98 | 2.63 | 4.21 | 5.44 | 2.73 |
| Spanish → English → es | **0.96 / 53%** | 0.88 / 23% | 0.81 / 2% | 0.73 / 8% | 0.93 / 41% |
| Hindi → English → hi-deva | **0.78 / 15%** | **0.80** / 3% | 0.55 / 1% | 0.56 / 2% | 0.63 / 6% |
| English → Spanish → en | **0.98 / 71%** | 0.95 / 52% | 0.79 / 25% | 0.75 / 15% | 0.97 / 64% |
| English → Hindi → en | **0.94 / 38%** | 0.91 / 35% | 0.83 / 27% | 0.84 / 14% | 0.68 / 7% |

The KGW max over the raw text and all 4 languages is close behind: 0.94 / 52%, 0.69 / 3%, 0.96 / 64% and 0.91 / 39%.

- **A real MT attack erases every watermark, just as Qwen's translation did.** KGW and Unigram are at or below chance, and only X-SIR keeps a little signal (0.59–0.70). The attack results from sections 6.3–6.6 were not an artefact of a weak translator.
- **A real MT defender recovers much more.**
  - With KGW, Spanish and English round trips reach 53–71% TPR at AUC 0.96–0.98. This is the paper's regime: its NLLB-600M defender gives mean AUC 0.91.
  - The largest gain is the round trip through Hindi. English → Hindi → English rises from 0.68 / 7% with Qwen to 0.94 / 38%. NLLB's Hindi is faithful enough that translating back recovers the original English wording.
- **Hindi as the source is still the hard case, but now partly recoverable.** Hindi → English → Hindi reaches 0.78 / 15% with KGW, against 0.63 / 6% with Qwen.
  - It stays well below Spanish, for two reasons. The Devanagari outputs carry few distinct tokens (section 6.6). And Qwen-7B's own Hindi is often barely coherent, so no translator can reproduce its wording.
- **KGW is the best base watermark for STEAM** once the translator is good. Semantic watermarks gain little from back-translation, because their score depends on the whole text's embedding, not on recovering exact tokens.
- **The mean-family calibration breaks on long back-translations.**
  - X-SIR and SIR-m z_ℓ assumes independent per-token scores. But all tokens of a text share one embedding-derived bias, so a small offset grows like √length.
  - NLLB's Turkish and Hindi back-translations of human articles run 440–600 tokens. They produce the top null scores, and τ* rises to 4.2–5.4 (2% of human texts exceed z = 4).
  - This affects the max statistic. The single-language results are less affected, but their TPR@τ* is depressed. A length-aware null, for example calibrated per length bin, would fix this.

### 6.8 A different LLM translator: Aya-Expanse-8B (code-switched, 7B)

Sections 6.3–6.5 used Qwen-7B as generator, attacker and back-translator. Here the same 7B watermarked GLUECoS and LinCE outputs are attacked and back-translated by Aya-Expanse-8B (setup in section 5.4), so the translator no longer shares the generator's weights or tokenizer. Aya is both attacker and back-translator, as Qwen was.

**Aya translates far more faithfully than Qwen-7B did.**

| | Qwen-7B | Aya-8B |
|---|---|---|
| English → Hinglish: changed / real Hinglish / Devanagari | 65 / 43 / 2 of 141 | 141 / 124 / 0 of 141 |
| Hinglish → English: changed | 123 of 141 | 137 of 141 |
| Spanglish → English: changed / in English | 95 / 104 of 112 | 106 / 111 of 112 |
| Spanglish → Spanish: changed | 15 of 112 | 31–42 of 112 |

Spanglish → Spanish stays mostly near-copies, because most "Spanglish" outputs are already Spanish (section 6.1).

**Translation attack, changed outputs** (calibrated z_ℓ; AUC / TPR@1%). The Qwen value from section 6.5 follows the arrow's left side: Qwen → Aya.

| attack | KGW | Unigram | SIR-m | X-SIR |
|---|---|---|---|---|
| Hinglish → English | 0.63 / 2% → 0.56 / 3% | 0.85 / 19% → 0.79 / 12% | 0.85 / 29% → **0.83 / 23%** | 0.81 / 20% → 0.71 / 12% |
| English → Hinglish | 0.69 / 14% → **0.44 / 0%** | 0.73 / 14% → 0.59 / 2% | 0.55 / 6% → 0.61 / 10% | 0.82 / 15% → 0.71 / 15% |
| Spanglish → English | 0.47 / 2% → 0.47 / 2% | 0.54 / 4% → 0.46 / 4% | 0.88 / 28% → **0.87 / 24%** | 0.86 / 27% → 0.83 / 19% |
| Spanglish → Spanish | 0.93 / 40% → 0.95 / 44% | 0.92 / 53% → 0.96 / 64% | 0.85 / 36% → 0.91 / 45% | 0.89 / 25% → 0.85 / 23% |

**STEAM with Aya back-translation, changed outputs** (AUC / TPR@τ*). "Chosen" picks one language on even snippets and evaluates on odd ones.

| | KGW | Unigram | SIR-m | X-SIR |
|---|---|---|---|---|
| τ* | 2.64 | 2.61 | 3.32 | 4.05 |
| Hinglish → English, max | 0.62 / 5% | 0.77 / 8% | 0.78 / 9% | 0.69 / 8% |
| English → Hinglish, max | 0.63 / 11% | 0.72 / 13% | 0.80 / 11% | 0.79 / 10% |
| Spanglish → English, max | 0.87 / 51% | 0.78 / 15% | **0.93** / 31% | 0.87 / 5% |
| Hinglish → English, chosen | hinglish 0.60 / 1% | hinglish **0.82 / 18%** | es 0.82 / **23%** | tr 0.70 / 12% |
| English → Hinglish, chosen | en 0.74 / 14% | en 0.79 / 20% | en **0.85 / 31%** | en 0.80 / 16% |
| Spanglish → English, chosen | es 0.91 / 51% | es 0.87 / 13% | es **0.95 / 60%** | es 0.91 / 47% |

- **A faithful LLM translator erases KGW at least as well as Qwen did.** English → Hinglish now drops to chance (0.44), where Qwen's frequent near-English "translations" left 0.69. The Qwen attack results were not inflated by copying.
- **The semantic watermarks' robustness on code-switched text holds with an independent translator.** SIR-m keeps 0.83–0.87 AUC on translations into English, almost the same as with Qwen (0.85–0.88). So it was not an artefact of the generator translating its own text. X-SIR loses a little more (0.71–0.83). The domain-mismatch caveat from section 6.6 still applies, since the negatives are the same.
- **Back-translation recovers Spanglish about as well as before, and Hinglish still poorly with KGW.**
  - Spanglish → English → Spanish: KGW 0.91 / 51% (Qwen 0.93 / 56%), SIR-m 0.95 / 60% (Qwen 0.95 / 53%).
  - Hinglish → English → Hinglish with KGW: 0.60 / 1%, no better than with Qwen (0.72 / 2%). Aya's romanized Hinglish (forced to Latin script) rarely matches the wording Qwen generated, so few KGW token pairs come back.
  - Unigram and SIR-m do better on Hinglish → English (0.82 / 18–23%), because they need individual tokens or overall meaning to return, not exact token pairs.
- **SIR-m with one chosen back-translation language is again the best overall detector,** now in all three real-translation directions: 0.95 / 60%, 0.85 / 31% and 0.82 / 23%.
- **Odd language choices for Hinglish → English** (Spanish for SIR-m, Turkish for X-SIR) come from 65–69 held-out snippets with small AUC differences between languages. Treat them as noise; English and Hinglish score within 0.03 of them.

### 6.9 Translation into a language outside the pair (two-step chains)

Every attack in sections 6.3–6.8 translates code-switched text into one of its own languages. An attacker could instead translate into an unrelated language. No direct attack of that kind was run in the first round, and STEAM only back-translated texts that had already been attacked, never the original watermarked text. But each STEAM back-translation into a language outside the pair is a **two-step chain that ends in a third language**, for example Hinglish → English (the attack, sampled) → Turkish (the back-translation, greedy). This section rereads those STEAM columns as attacks. A one-step attack straight into a third language follows below.

Cells are AUC on outputs the attack really changed, with the final language's calibrated z_ℓ against human texts sent through the same last step (section 5.7). Qwen-7B is the translator in both steps, seed 42.

| Chain (7B, Qwen) | n | KGW | Unigram | SIR-m | X-SIR |
|---|---|---|---|---|---|
| Hinglish → English → **Spanish** | 116–129 | 0.50 | 0.59 | 0.72 | 0.67 |
| Hinglish → English → **Turkish** | 116–129 | 0.57 | 0.55 | 0.65 | 0.69 |
| English → Hinglish → **Spanish** | 57–69 | 0.45 | 0.41 | 0.60 | 0.69 |
| English → Hinglish → **Turkish** | 57–69 | 0.53 | 0.59 | 0.68 | 0.72 |
| Spanglish → English → **Hinglish** | 91–96 | 0.56 | 0.56 | 0.75 | 0.77 |
| Spanglish → English → **Turkish** | 91–96 | 0.56 | 0.53 | 0.76 | 0.77 |
| Spanglish → English → **Hindi (Devanagari)** | 91–96 | 0.55 | 0.58 | 0.32 | 0.56 |
| *One-step attack into a pair language, for comparison (6.3, 6.5)* | | 0.47–0.69 | 0.54–0.85 | 0.55–0.87 | 0.81–0.86 |

- **KGW and Unigram are erased whatever the final language** (0.41–0.59), as in the in-pair attacks.
- **The 14B run with 21 languages (KGW) confirms this across language families.** Every language outside the pair (German, French, Russian, Chinese, Japanese, Korean, Arabic, Bengali, Swahili, Indonesian, Vietnamese and others) ends at 0.42–0.62 for the Hinglish chains and 0.52–0.68 for Spanglish → English. The only higher endpoints are languages already in the pair or close to it: romanized Urdu for Hinglish (0.63–0.71), and Portuguese and Italian for Spanglish (0.66–0.68).
- **SIR-m and X-SIR keep a moderate signal after two steps** (0.60–0.77 into Spanish, Turkish or Hinglish). That's below their one-step numbers (0.81–0.87), so each extra translation removes some of the signal but not all of it.
- **The same holds with Aya-Expanse-8B as translator (section 6.8).** SIR-m keeps 0.57–0.77 into Spanish and Turkish; KGW is at 0.42–0.57.
- **The SIR-m and X-SIR drops into Devanagari Hindi (0.26–0.32 for SIR-m, including the Aya run) are probably a scoring artefact**, not robustness in reverse. Devanagari back-translations are several times longer than the human ones, and the SIR scores are not length-normalised (section 6.7).
- **Caveats.** These chains always pass through English (or through Hinglish for English-source text), and the last step is greedy rather than sampled. The Spanglish → Spanish chains have only 12–15 changed texts and are left out.

**One-step attack into a third language.** `experiments/third_lang.py` translates every watermarked text (GLUECoS Hinglish and English, LinCE Spanglish; all four methods, 7B) directly into German, Turkish and Chinese with Qwen-7B. The settings and prompt are the same as the main attack: sampled, "Translate the following text into {language}. Output only the translation." Every human text is translated the same way, to supply calibration (even snippets) and negatives (odd snippets) in each target language. KGW and Unigram are rescored with unique units (section 5.6). Almost every output is a real rewrite (125–141 of 141 and 109–112 of 112 changed; Chinese outputs must also be mostly Chinese characters). Cells are AUC / TPR at 1% FPR on changed outputs.

| One-step attack (7B, Qwen) | KGW | Unigram | SIR-m | X-SIR |
|---|---|---|---|---|
| Hinglish → German | 0.55 / 5% | 0.57 / 2% | 0.65 / 5% | 0.79 / 28% |
| Hinglish → Turkish | 0.57 / 12% | 0.60 / 6% | 0.75 / 17% | 0.79 / 28% |
| Hinglish → Chinese | 0.58 / 2% | 0.52 / 9% | 0.59 / 7% | 0.63 / 14% |
| English (GLUECoS) → German | 0.44 / 4% | 0.49 / 0% | 0.64 / 1% | 0.73 / 14% |
| English (GLUECoS) → Turkish | 0.53 / 3% | 0.53 / 0% | 0.67 / 6% | 0.66 / 8% |
| English (GLUECoS) → Chinese | 0.64 / 3% | 0.41 / 4% | 0.63 / 4% | 0.71 / 6% |
| Spanglish → German | 0.64 / 5% | 0.64 / 4% | 0.78 / 10% | 0.84 / 4% |
| Spanglish → Turkish | 0.72 / 3% | 0.63 / 1% | 0.76 / 9% | 0.74 / 4% |
| Spanglish → Chinese | 0.66 / 4% | 0.68 / 2% | 0.51 / 4% | 0.66 / 10% |
| *In-pair attack into English, for comparison (6.5)* | 0.47–0.63 | 0.54–0.85 | 0.85–0.87 | 0.81–0.86 |

- **A single translation into an unrelated language erases KGW and Unigram just as an in-pair translation does** (0.41–0.72 AUC, at most 12% detected). The slightly higher Spanglish numbers (0.63–0.72) come with near-zero TPR, so they don't give a usable detector.
- **The semantic watermarks lose more of their robustness than when translating into English.** SIR-m and X-SIR keep 0.59–0.84 into German and Turkish, below their 0.81–0.87 into English. Chinese is the hardest target for them (0.51–0.71). A plausible reason is that the multilingual embedding that seeds their bias aligns English best, and Chinese in a different script least, with the code-switched source; this wasn't tested directly.
- **One step and two steps give similar results.** The two-step chains above land in the same ranges, so the intermediate English step neither helps nor hurts the attacker much.
- **Caveats.** Seed 42 only. The negatives in each language are 140 translated human texts for GLUECoS (70 snippets, English and Hinglish) and only 56 for LinCE, so TPR@1% rests on the single highest human score. Prefer AUC for comparisons.

## 7. Limitations

- **The translator is weak in sections 6.1–6.6.** There, the same Qwen model is generator, attacker and back-translator; the paper uses Google Translate and NLLB. Low post-attack scores partly reflect rewriting, not faithful translation, especially for 1.5B.
  - Section 6.7 repeats FLORES with NLLB. The attack conclusions hold, but back-translation recovery was understated.
  - NLLB can't produce Hinglish, so section 6.8 repeats the code-switched experiments with Aya-Expanse-8B as translator. The attack and recovery conclusions hold. Aya is still an LLM and serves as both attacker and defender, which favours the defender.
- **Language labels are heuristic.** They come from function-word shares and the Devanagari character count (`experiments/langcheck.py`). The Spanglish counts are upper bounds.
- **There are few negatives.** With 196 held-out human texts, TPR@1% and τ* rest on the top 1–2 scores. γ_ℓ for back-translation languages comes from model back-translations, not native text. Human snippets are also shorter than watermarked ones (about 100–145 tokens against about 210).
- **Single seed and key (being addressed).** The results in section 6 come from one seed and one key (replicate 0). Two more replicates, each with a new seed and new keys for every method, are running (section 5.1), and section 6 will be updated to report mean ± sd.
- **Watermark strengths are not matched.** X-SIR and SIR-m use δ = 1, half of KGW's δ = 2, so the method comparison is not at equal text quality.
- **Devanagari back-translations were truncated.** Qwen spends about one token per Devanagari character, but STEAM capped back-translations at 400 tokens. That cut off 56–82% of the hi-deva candidates (7B and 14B; for example 358/564 at 7B GLUECoS). Low hi-deva AUCs therefore partly reflect truncation. This doesn't affect the Hinglish (romanized) results. The FLORES runs use a 1,400-token cap, which only about 4% of hi-deva back-translations reach, and Hindi recovery is still weak there (section 6.6).
- **FLORES was run at 7B only.** It has 300 held-out human negatives (100 per language), so TPR@1% rests on the top 3 scores.
- **This is a simplified STEAM.** It uses a fixed 5- or 21-language pool evaluated exhaustively, not 126 languages with Bayesian optimisation. The human null mixes English, Hinglish and Spanglish.

## 8. Next steps

1. Extend the NLLB translator (section 6.7) to Spanglish → English, with NLLB treating Spanglish as Spanish. Try a commercial MT attacker (Google) as in the paper.
2. Use more and length-matched human negatives per language (for example mC4 Spanish and Hindi) to tighten TPR@1% and τ*.
3. Match watermark strength across methods (equal perplexity), use several seeds and keys, and add X-KGW.
4. Give X-SIR a dictionary that covers romanized Hinglish and multi-token Hindi words. Test whether clusters then help on Hindi.
5. Test the domain-mismatch hypothesis from section 6.6. Rescore the code-switched SIR-m/X-SIR outputs against generated, unwatermarked chat and tweets instead of human text.
6. For Hindi, try a tokenizer-aware fix: score at the word level, or use a model with a Devanagari-efficient tokenizer.
7. Combine the two working ideas: a semantic watermark with source-language back-translation, plus language identification so the detector can pick the back-translation language automatically.

## 9. Files

| path | contents |
|---|---|
| `qwen_watermark.py` | generate / check CLI over MarkLLM (`--algorithm`, `--config`) |
| `experiments/gluecos_mt.py`, `lince_spaeng.py` | generation and translation attack (`--model`, `--method {kgw,unigram,xsir,sirm}`) |
| `experiments/flores_mono.py` | FLORES-200 monolingual control: en/es/hi-deva generation and translation attacks |
| `experiments/llm_translate.py` | Aya-Expanse-8B (or any chat LLM, `--translator`) attack and back-translation over existing generation files → `*_aya_cuda.jsonl`; Devanagari suppressed for Hinglish targets. Metrics in `results/replicates/metrics_7b{,_unigram,_xsir,_sirm}_aya_r0.log` |
| `experiments/third_lang.py` | One-step translation of watermarked and human texts into languages outside the pair (default Turkish, German, Chinese) → `results/third_*.jsonl`; `score` subcommand → `results/replicates/third_lang_r0.json` (section 6.9) |
| `experiments/nllb_pipeline.py` | NLLB-200 attack and back-translation over existing FLORES outputs → `*_nllb_cuda.jsonl`; sentence cache in `results/nllb_cache/` |
| `experiments/steam.py` | back-translation into the candidate pool |
| `experiments/rescore_unique.py` | unique-pair (KGW) or unique-token (Unigram) rescoring → `results/unique/` |
| `experiments/metrics.py` | AUC, TPR@1%, z_ℓ, STEAM max and τ*, held-out language selection (`--family kgw\|mean`) |
| `experiments/xsir_qwen_mapping.py` | X-SIR / SIR-m token-cluster mappings for Qwen |
| `experiments/run_model.sh` | submits the full Slurm pipeline for one model and method |
| `configs/` | watermark configs |
| `results/` | all texts, detections and metrics logs (`*_cuda.jsonl`, `metrics_*.{json,log}`). FLORES: `flores_mono_7b{,_unigram,_xsir,_sirm}_cuda.jsonl`, metrics in `unique/metrics_flores_7b{,_unigram}_cuda.log` and `metrics_flores_7b_{xsir,sirm}_cuda.log` |
| `experiments/gluecos_mt_report.md` | detailed chronological notebook, with reproduction commands |
