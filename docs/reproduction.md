# Reproducing the Sun Thunders submission

[Back to the project](../README.md) · [Full methodology](methodology.md)

Run all commands from the repository root. The competition data and model weights are not bundled.

**Public leaderboard macro F0.5: 0.979038** · 8,198,175 candidate pairs (4.73 per Source-1 entity) ·
5,736,613 matches

![pipeline](pipeline.png)

Three-stage pipeline that regenerates `output/matching_results.tsv` and `output/candidate_pairs.tsv`
from the raw challenge data:

| Stage | Script | Hardware we used | Time in our run |
|---|---|---|---|
| 1. Normalise → block → 48 pairwise features → LightGBM | `src/run_pipeline.py` | AWS r6i.2xlarge (8 vCPU, 64 GB) | ≈ 9 h (32,122 s) |
| 2. Re-score the best candidates with two fine-tuned multilingual cross-encoders | `src/er_boost.py prep` + `ce` | Kaggle, 2 × NVIDIA T4 | ≈ 2 h |
| 3. Blend + threshold → output files | `src/make_final.py` | any CPU | ≈ 3 min |

Only the provided training data is used for training and tuning — no external data, APIs or geocoders.
The only external artefact is the pretrained open model `intfloat/multilingual-e5-small`
(MIT licence, 118M parameters), downloaded from Hugging Face in stage 2.


## 1. Environment
- Python 3.11+ (we ran 3.11 and 3.12; the pinned packages need ≥ 3.11), Linux; stage 2 needs a CUDA GPU (two GPUs run both folds in parallel)
- `pip install -r requirements.txt`

## 2. Data layout

Use a local copy of the challenge files that you have permission to access. Keep them out of Git.
```
dataset/
├── train/ train_source1.tsv train_source2.tsv train_source3.tsv train_ground_truth.tsv
└── test/  test_source1.tsv  test_source2.tsv  test_source3.tsv
```

## 3. Run
One command (all stages + validation):
```bash
bash run.sh dataset
```
or step by step:
```bash
# Stage 1 (CPU): transliteration table, blocking, features, LightGBM (2-fold, entity-grouped)
#   writes work/oof_artifacts.npz (out-of-fold training pairs + probabilities)
#   and    work/test_artifacts.npz (all test candidate pairs + probabilities)
python3 src/run_pipeline.py --data dataset --out output_stage1 --work work --threads 8 --train-query-frac 0.25

# Stage 2 (GPU): pick the pairs to re-score, then train + score the two cross-encoders
python3 src/er_boost.py prep --data dataset --oof work/oof_artifacts.npz --test work/test_artifacts.npz --work boost
python3 src/er_boost.py ce   --data dataset --oof work/oof_artifacts.npz --test work/test_artifacts.npz --work boost

# Stage 3: final decision + both output files
python3 src/make_final.py --work boost --out output

# Check both files against the submission rules (+ summary statistics)
python3 src/validate_outputs.py --matching output/matching_results.tsv \
    --candidate output/candidate_pairs.tsv --test-dir dataset/test
```
`output_stage1/` holds LightGBM-only decisions from stage 1; it is not part of the final result.
Stage 2 is resumable: finished steps in `boost/` are skipped on restart. Stage 3 needs `boost/` and the
stage-1 `work/test_artifacts.npz` (pass `--test` if it lives at another path than during stage 2).
`run.sh` writes the final files to `output/` next to itself.

Settings of the final run (they are the defaults in `er_boost.py` / `make_final.py`):
- pairs re-scored: top-4 stage-1 candidates of every record with LightGBM p ≥ 0.003 (8,198,175 test pairs)
- cross-encoder: `intfloat/multilingual-e5-small`, 2 folds split by Source-1 entity, 2 epochs, batch 128,
  AdamW lr 6e-5, max length 128, fp16; training pairs = all pairs with LightGBM p < 0.99 or label 0
  plus 30% of the easy positives
- decision: score = 0.5 · LightGBM p + 0.5 · sigmoid(mean logit of the two cross-encoders); a record joins
  its highest-scoring entity if score ≥ 0.65

Multi-threaded LightGBM and GPU training are not bit-exact across machines, so a re-run can differ from our
leaderboard file in a handful of borderline records (ours: 5,736,613 matches).

## 4. Tests

The standalone command only requires NumPy, pandas and anyascii. The first command also requires pytest.
```bash
python3 -m pytest tests -q        # 11 unit tests, no data or GPU needed
python3 tests/test_pipeline.py    # same tests without pytest
```
During the challenge we also ran the pipeline end to end on synthetic data in the competition format. See the [verification notes](methodology.md#54-verification-and-reproducibility) for the scope of that check.

## 5. Code map
| file | role |
|---|---|
| `src/normalize.py` | script romanisation (anyascii + learned table), OCR repair, legal-suffix / address canonicalisation (US / India / France) |
| `src/build_translit.py` | learns the native-script → English token table from the training pairs |
| `src/blocking.py` | per-country multi-channel TF-IDF top-k retrieval + pre-filter |
| `src/keyblock.py` | rare-key blocking channels (house number + street, rare name-token pairs, squashed / domain-style names) |
| `src/features.py` | 48 pairwise + competition features (parallel, chunked) |
| `src/evaluate.py` | exact macro F0.5 and arg-max decoding |
| `src/run_pipeline.py` | stage 1 orchestration (LightGBM: 255 leaves, lr 0.05, 800 rounds, 2-fold by Source-1 entity); saves the OOF / test artefacts used by stage 2 |
| `src/er_boost.py` | stage 2: pair selection (`prep`) and the 2-fold cross-encoders (`ce`) |
| `src/make_final.py` | stage 3: blend, threshold, `matching_results.tsv` and `candidate_pairs.tsv` |
| `src/validate_outputs.py` | submission-rule checks (format, one record → one entity, matches ⊆ candidates, ids, countries) + statistics |
| `src/postprocess.py` | decoder experiments from development (per-entity expected-F0.5 decoding); not used for the final outputs |
| `src/experiments/graph_stacker.py` | graph / collective stacker; evaluated (LB 0.972976) but not used for the final outputs |
| `tests/test_pipeline.py` | unit tests |
| `docs/` | pipeline diagram, leaderboard progression, distribution of the final output |

## 6. Results
![leaderboard](leaderboard.png)
![output](output_distribution.png)
