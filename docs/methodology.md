# Amazon ML Challenge 2026 · Business Entity Resolution

[Project overview](../README.md) · [How to reproduce the run](reproduction.md)

**Team** · Sun Thunders  
**Team lead and primary developer** · [Aditya Nadhediya](https://github.com/Adityacoderx)  
**Acknowledgements** · Sidharth Shekhawat and the rest of Team Sun Thunders  
**Final leaderboard submission:** 26 September 2026 — public LB macro F0.5 **0.979038**

| At a glance | |
|---|---|
| Public leaderboard (macro F0.5) | **0.979038**, up from 0.9675 for our first submission |
| Candidate pairs (`candidate_pairs.tsv`) | **8,198,175**, i.e. **4.73 per Source-1 entity** |
| Matches (`matching_results.tsv`) | 5,736,613 records assigned to 1,630,540 of 1,732,544 test entities |
| Blocking recall (full-scale out-of-fold) | 98.19% after retrieval, 98.05% after the learned filter |
| Models | LightGBM (48 features) + two fine-tuned `multilingual-e5-small` cross-encoders (118M parameters, MIT) |
| Out-of-fold AUC on re-scored pairs | LightGBM 0.9950, cross-encoder 0.9972, blend **0.9983** |
| External data | none; only the provided training data and an openly licensed pretrained model |
| Verified | both output files pass our validator (format, one record → one entity, matches ⊆ candidates) |

---

## 1. Executive Summary
We treat the task as **record-to-entity assignment**: every Source-2/3 record belongs to at most one
Source-1 entity, so instead of clustering 12M records we ask, for each record, *which entity is it, if any?*
The pipeline has three stages:

1. **Normalise → block → LightGBM (CPU).** Names and addresses are normalised, including a
   transliteration table *learned from the training pairs* that maps romanised Devanagari/Telugu names
   back to their English form. Each record retrieves candidate entities in its own country through
   several TF-IDF and rare-key channels. A LightGBM model scores every (entity, record) pair with 48
   string, number and *competition* features (how much better an entity fits than the runner-up).
2. **Cross-encoder re-scoring (GPU).** The best candidates of each record (top-4 with LightGBM p ≥ 0.003,
   4.73 pairs per Source-1 entity) are re-scored by two fine-tuned multilingual cross-encoders
   (`intfloat/multilingual-e5-small`) that read both records as text.
3. **Blend and decide.** score = 0.5 · LightGBM p + 0.5 · cross-encoder p. Every record joins its
   best-scoring entity only if score ≥ 0.65, which keeps precision high, as F0.5 requires.

![Data flow from raw records to validated assignments](pipeline.png)


The cross-encoder stage lifted the public leaderboard from 0.971101 (LightGBM alone) to **0.979038**.

---

## 2. Methodology

### 2.1 Problem Analysis
- Train: 2.21M S1, 5.03M S2, 5.29M S3. Test: 1.73M S1, 4.89M S2, 5.08M S3.
- 5.6% of S1 entities are singletons; most have 2–6 matches (≈ 3.46 matched records per entity on average).
- ~26% of training S2/S3 records match **no** S1 entity (distractors — variants of entities absent
  from S1). In test the share is clearly higher: only 57.5% of test records end up matched by our final
  model, which points to roughly 40% distractors. Distractors are the main source of false merges.
- 100% of true matches share the country label, so blocking is partitioned by country.
- ~4% of matched records have an empty address, so name-only evidence must be supported.
- Name noise: legal-suffix swaps (P.C.↔LLC, Pvt↔Private), bracketed descriptors, junk prefixes
  (`>>`, `--`), OCR digit/letter swaps (`5hivam`, `Metropo1itan`), accents, word re-ordering,
  domain-style names (`DREAMIMPEXPRIVATE.COM`), appended phone numbers, native scripts
  (Devanagari, Telugu, …) and occasionally a completely different trade name at the same address.
- Address noise: component re-ordering, `null` placeholders, leading zeros (`0021347`),
  ordinals (`SIXTH`, `6rd`), state name/abbreviation swaps, missing components, and
  **one-digit perturbations of house numbers** (414↔415, 271↔2716).
- Test adds an unseen country (France, ~15% of test) with its own legal forms (SARL, SAS, SASU,
  EURL, SCI, SNC, Cie) and abbreviations (R., AV., BD., ALL, N°, BIS).

**What this implies for the design**

| Observation | Design decision |
|---|---|
| F0.5 weights precision 4× more than recall, and ~40% of test records are distractors | one record → at most one entity, strict threshold, a second model that reads the full text |
| true matches never cross countries | block per country: smaller indexes, no cross-country false merges |
| native scripts in S2/S3, English in S1 | romanise with anyascii, then learn a token table from training pairs |
| one-digit house-number changes separate true matches from look-alike distractors | dedicated number features (shared, conflicting, ≤ 1-edit match) and a cross-encoder that reads the digits |
| France is absent from training | no country feature in any model; French legal forms and abbreviations handled in normalisation |

### 2.2 Solution Strategy
**Approach Type:** multi-channel blocking → LightGBM pair scorer → fine-tuned cross-encoder re-scoring →
blended score with one-record-one-entity decoding.

**Core Innovations:**
1. **Learned transliteration table** (537 entries from 551,240 native-script training pairs, e.g.
   `imtrnesnl→international`, `sivm→shivam`, `praivet→private`). It uses only training data.
2. **Competition features:** the rank and margin of each entity among a record's candidates. They let the
   model reason "this record fits entity A, but fits entity B even better" and are the single most
   important LightGBM signal.
3. **Two-fold cross-encoder trained on the hard pairs.** Each model is trained on half of the training
   entities and scores the other half, so every training pair gets an honest out-of-fold score; test
   uses the average of both models. Training focuses on the pairs LightGBM is unsure about.
4. **Precision-first decoding:** one record → at most one entity, with a single threshold chosen on
   out-of-fold macro F0.5. The same rule applies to every country (country is treated as an open set).

---

## 3. Candidate Generation (Blocking)

**Stage 1a: retrieval (per country, record side).** Each S2/S3 record retrieves S1 entities with sparse
TF-IDF cosine top-k (`sparse_dot_topn`):
- **name channel:** character 3-grams of the normalised core name (top-3)
- **address channel:** address word tokens incl. normalised numbers (top-3)
- **combo channel:** core-name words + address words (top-10), the strongest single channel
- **rare-key channels** (`keyblock.py`): exact keys such as house number + street, rare name-token
  pairs and squashed / domain-style names (up to 4 extra candidates per record)
- union of channels, then a pre-filter keeps the 8 best by retrieval score (+ key candidates)

**Stage 1b: learned filter.** The LightGBM scorer ranks each record's candidates; the **top-4 with
probability ≥ 0.003** go to the final model. This is the set the final model runs inference over, so it
is what `candidate_pairs.tsv` contains.

| Step | Test pairs | Per Source-1 entity | Recall (out-of-fold, full scale) |
|---|---|---|---|
| all S1 × (S2+S3) pairs inside each country | > 10¹² | — | 100% |
| stage 1a: multi-channel retrieval | 97,367,233 | 56.2 | 98.19% |
| **stage 1b: LightGBM top-4, p ≥ 0.003 → `candidate_pairs.tsv`** | **8,198,175** | **4.73** | **98.05%** |

The filter costs 0.14 points of recall while cutting the candidate set by 12×. Of the final candidate
pairs, 70% become matches; 98.4% of test entities have at least one candidate.

**How we ensured true matches were not lost:** independent channels (a corrupted address can still match
by name and vice versa; numbers and squashed names have their own keys). Recall was measured on the
out-of-fold training sample at full scale: every sampled record competes against the complete 2.2M-entity
training index, exactly as at test time, so the recall numbers are not flattered by a small index.

---

## 4. Matching Model

### 4.1 Stage-1 model: LightGBM pair scorer
**Features used (48):**
- Name: rapidfuzz ratio / token-set / token-sort on the full name; ratio / token-set / partial /
  Jaro-Winkler on the core name (legal suffixes removed); space-free partial ratio (domain-style names);
  IDF-weighted core-token coverage in both directions; Monge-Elkan; squashed-name containment and
  initials match; first-token equality; core-name lengths; TF-IDF char-3gram name cosine
- Address: token-set / token-sort / partial ratios, number-free token-set ratio (street + city),
  IDF-weighted token coverage in both directions, TF-IDF word cosine, token count, empty-address flag
- Numbers: shared count / Jaccard / coverage, longest shared number, counts per side,
  **conflicting long numbers**, **fuzzy number match (≤ 1 edit)**, longest-number ratio, postcode match
- Other: combined name+address cosine, blended retrieval score, native-script flag, source (S2/S3)
- Competition: rank, margin and best alternative of the blended retrieval score among the record's
  candidates; rank and margin of the name and address cosines; number of candidates

**Model type:** LightGBM binary classifier (255 leaves, learning rate 0.05, 800 rounds, min 200 rows
per leaf, feature fraction 0.7, bagging 0.8, L2 2.0), 2-fold cross-fitting grouped by Source-1 entity
(out-of-fold probabilities for training records, fold average for test).  
**Training data:** the complete Source-1 index with 25% of the training entities and their S2/S3
records (plus distractors) as queries: 2.58M records, 25.0M candidate pairs. Every record competes
against the full entity pool exactly as at test time.

### 4.2 Stage-2 model: fine-tuned multilingual cross-encoder
**Why:** hand-made similarity features compress two records into 48 numbers. The hardest errors — a
distractor branch of the same brand, a one-digit house-number change, a transliterated name — need a
model that reads both records token by token and attends across them.
- **Model:** `intfloat/multilingual-e5-small` (MIT licence, 118M parameters) with a 1-logit
  classification head (`AutoModelForSequenceClassification`), fine-tuned end-to-end.
- **Input:** `"<S1 name> | <S1 address>"` and `"<record name> | <record address>"` as a sentence pair,
  after anyascii romanisation and lower-casing, max length 128 tokens.
- **Training pairs:** the stage-1b pairs of the out-of-fold training sample (2.32M pairs). To focus on
  hard decisions we keep every pair with LightGBM p < 0.99 or label 0, plus 30% of the easy positives
  (≈ 572k pairs per fold, 61% positive).
- **Two folds by Source-1 entity:** model 0 trains on fold 0 and scores fold 1, model 1 the reverse;
  both score all 8.2M test pairs and their logits are averaged. One model per GPU, in parallel.
- **Training:** 2 epochs, batch 128, AdamW (lr 6e-5, weight decay 0.01), 5% linear warm-up then linear
  decay, gradient clipping 1.0, fp16 mixed precision, binary cross-entropy. ≈ 40 min training +
  ≈ 50–65 min to score all 8.2M test pairs per model on one T4 (length-sorted batches).
- **Out-of-fold AUC on the re-scored pairs:** LightGBM 0.9950, cross-encoder **0.9972** (both folds),
  average of the two **0.9983**. The two models make different mistakes, which is why the blend beats both.

### 4.3 Final decision
score = 0.5 · p_LightGBM + 0.5 · sigmoid(mean cross-encoder logit). Each record joins its highest-scoring
candidate entity if score ≥ **0.65**; otherwise it stays unmatched. Weight and threshold were chosen with
a small grid search on the out-of-fold scores (w_LightGBM ∈ {0.3, 0.4, 0.5, 0.6, 0.7}, threshold
0.50–0.80, exact macro F0.5), run interactively in our notebook; 0.5 / 0.65 was within 0.0002 of the best
grid point and gave our best leaderboard score. The chosen values are the defaults of `make_final.py`.

### 4.4 Engineering for scale
- **Memory:** pairs are kept as integer index arrays (record, entity, score) in NumPy; in stages 2–3
  per-record operations (rank, margin, arg-max) are vectorised with `lexsort` / `reduceat`.
- **Parallelism:** feature building in chunked multiprocessing workers; TF-IDF top-k with
  `sparse_dot_topn`; the two cross-encoders run as separate processes, one per GPU.
- **Resumability:** stage 2 saves every step (pair selection, models, scores in 1M-pair chunks) and skips
  finished work on restart, which matters on time-limited notebooks.
- **No label leakage:** both stages split folds by Source-1 entity, so every out-of-fold score comes from
  a model that never saw that entity's matching pairs.

---

## 5. Results and error analysis

### 5.1 Leaderboard progression (public LB, macro F0.5)

| Submission | Public LB | Δ |
|---|---|---|
| v1: blocking + LightGBM, threshold 0.55 | 0.9675 | |
| v2: + rare-key blocking channels and new features, threshold 0.85 | 0.971101 | +0.0036 |
| v2 + graph / collective stacker (not kept, see 5.3) | 0.972976 | +0.0019 |
| v2 + DistilBERT-multilingual cross-encoder, blend threshold 0.80 | 0.976471 | +0.0054 vs v2 |
| **v2 + 2-fold e5-small cross-encoder, blend threshold 0.65 (final)** | **0.979038** | **+0.0079 vs v2** |

![Public macro F0.5 across five submissions](leaderboard.png)

Out-of-fold (training sample): LightGBM alone at its threshold had precision 0.9967 and recall 0.9428;
the final blend has precision 0.9988 and recall 0.9559 (recall counts blocking misses as errors). The
cross-encoder raised recall *and* precision at the same time.

**Sanity checks on the final test output** (computed with `src/validate_outputs.py` on the exact files):

| Check | Result |
|---|---|
| header and row format of both files | ok |
| every record in at most one entity | ok |
| every matched pair is a candidate pair | ok (0 of 5,736,613 outside) |
| Source-1 rows | 1,732,544 (all test entities) |
| entities left without a match | 102,004 = **5.9%**, close to the 5.6% singleton rate in training |
| matches per entity | **3.31** on average (3.52 per matched entity); training ≈ 3.46 × our out-of-fold recall 0.956 ≈ 3.31 |
| matched records by source | S2 2,784,619 / S3 2,951,994 |

The predicted cluster sizes closely follow what the training data and our out-of-fold recall predict,
although the model is never told that distribution — a good sign that the threshold is neither merging
distractors in nor dropping real matches out. 

![Matches and candidate counts per entity](output_distribution.png)

**Provenance of the original submission files** (excluded from this repository)  
 `matching_results.tsv` is the exact file uploaded to the leaderboard
(LB 0.979038, 5,736,613 matches). `candidate_pairs.tsv` was regenerated on 2 October 2026 from the same stage-1
artefacts (pairs selected by `er_boost.py prep`, written by `make_final.py`); this step is deterministic,
so it is the exact set the final model scored (8,198,175 pairs).

### 5.2 Error analysis
- **Common false positives (wrong merges):** distractor records whose name and address closely resemble
  a Source-1 entity (same brand, different branch or house number); generic names with empty addresses.
  The cross-encoder mostly helps here — it reads the full address and catches small number differences,
  which is why precision rose from 0.9967 to 0.9988 out of fold.
- **Common false negatives:** ~2% of matched records never reach the candidate set (1.8% are missed by
  retrieval and 0.14 points more by the learned filter), typically with heavy noise in both name and
  address, or a trade name unrelated to the legal name; the rest are mainly empty-address records with
  common names and multi-digit house-number changes.
- **France (unseen in training):** handled by the same normalisation and models. We tested
  France-specific variants on the leaderboard — LightGBM-only decisions for France (0.9782) and a lower
  France threshold (0.978397) — both were worse than the uniform rule (0.979038), so the final
  submission treats all countries identically. The multilingual cross-encoder generalised to French
  text without any French training pairs.

### 5.3 What did not work, and why
- **Graph / collective stacker** (`experiments/graph_stacker.py`): a LightGBM stacker that also sees how
  each record relates to the other records attracted by the same entity (S2↔S3 similarity). Best
  out-of-fold score of all variants, but only 0.972976 on the leaderboard. The cause: our out-of-fold
  sample contains 25% of the entities *with all their records*, but only 25% of the distractors and of
  other entities' records. Each sampled entity therefore sees about 4× fewer false-positive sources than
  on test, which flatters any model that trades precision for recall. Simple blends transfer to test much
  better than learned stackers under this shift.
- **Country-specific thresholds / models for France:** see 5.2; both lost to the uniform rule.
- **DistilBERT-multilingual cross-encoder:** 0.976471. Replacing it with two fold-wise e5-small models
  trained on the hard pairs gave +0.0026.
- **Per-entity expected-F0.5 decoding** (`postprocess.py`): explored during development; the final
  submission keeps the simpler single-threshold rule.

### 5.4 Verification and reproducibility
- `src/validate_outputs.py` checks both output files against the submission rules (section 5.1 table).
- `tests/test_pipeline.py`: 11 unit tests for the normaliser (OCR repair, legal forms, transliteration,
  ordinals, states, leading zeros), the exact metric, the decoding helpers and the validator.
- The complete pipeline (`run.sh`: stage 1 → stage 2 → stage 3 → validator) was run end-to-end on a
  synthetic dataset in the competition format to confirm that the submitted code regenerates both files.
- Given the stage-1 artefacts, pair selection (`candidate_pairs.tsv`) is fully deterministic; stage 2
  fixes the NumPy and PyTorch seeds. Multi-threaded LightGBM and GPU training are not bit-exact across
  machines, so a full re-run can differ from our leaderboard file in a handful of borderline records.

---

## 6. Conclusion
Precision-oriented blocking with a learned transliteration table, a LightGBM scorer with competition
features, and a fine-tuned multilingual cross-encoder blended at a single, metric-tuned threshold
resolve noisy multi-source business records at full scale (≈ 24M records) with 4.73 candidate pairs per
Source-1 entity. The main lessons:
1. **Measure blocking recall at full scale** — against the complete entity index, not a sample.
2. **Let the model compare candidates against each other** (competition features), not only score pairs
   in isolation.
3. **Add a text model that reads both records**; it fixes exactly the errors similarity features miss.
4. **Keep the final decision simple** — out-of-fold estimates can be optimistic when the validation
   sample does not reproduce the test-time density of distractors.

**Next steps we would take:** build the validation sample with test-like distractor density (record-level
rather than entity-level sampling) so that stackers can be tuned honestly; use S2↔S3 agreement as
evidence once that sample exists; and try a larger cross-encoder (e.g. `multilingual-e5-base`) on the
same hard-pair set.

---

## Appendix

### A. Running the solution

For the code map, dataset layout and stage-by-stage commands, see the [reproduction guide](reproduction.md).

### B. Compute, models and rules
- Stage 1: AWS EC2 r6i.2xlarge (8 vCPU, 64 GB), ≈ 9 h. Stage 2: Kaggle notebook with 2 × NVIDIA T4,
  ≈ 2 h. Stage 3: CPU, ≈ 3 min.
- Models: LightGBM (MIT); `intfloat/multilingual-e5-small` (MIT, 118M parameters). An earlier submission
  used `distilbert-base-multilingual-cased` (Apache-2.0, 134M). All far below the 8B-parameter limit.
- No external data, lookups, geocoding or APIs. Training and all tuning use only the provided training
  data; the pretrained open model weights are the only external artefact.
