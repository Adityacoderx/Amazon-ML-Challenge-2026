<p align="center">
  <img src="docs/sun-thunders.svg" width="100%" alt="Amazon ML Challenge 2026 · Business Entity Resolution · Team Sun Thunders">
</p>

<p align="center">
  <strong>Top 1,000 of 32,000+ teams</strong> &nbsp; · &nbsp; <strong>~0.98 public macro F0.5</strong> &nbsp; · &nbsp; <strong>72 hours</strong>
</p>

<p align="center">
  <a href="docs/methodology.md">Technical report</a> &nbsp; · &nbsp;
  <a href="#run-it-locally">Try the example</a> &nbsp; · &nbsp;
  <a href="docs/reproduction.md">Reproduce the run</a>
</p>

**Would you merge two dental clinics with the same name if their street numbers differed by one digit?** That was the hard part of matching businesses across three data sources. A single digit could be a typo or the only clue that two branches were different.

I’m [Aditya Nadhediya](https://github.com/Adityacoderx), **team lead and primary developer** of Sun Thunders. I built most of the matching pipeline, from cleaning names and retrieving candidates to training the models and validating the final files.

The challenge supplied roughly **24 million records** across training and test sets. For each incoming record, the system could choose one reference business or leave it unmatched. Our final submission assigned **5,736,613 records to 1,630,540 businesses**.

## What one digit changes

These synthetic records go through the [same normalizer](src/normalize.py) used in the submission.

| Business name as received | Address as received | Numbers after cleanup |
| :--- | :--- | :--- |
| `>> Metropo1itan Dental P.C.` | 414 SIXTH Avenue, Austin, Texas 78701 | `414, 6, 78701` |
| `Metropolitan Dental LLC` | 6th Ave 414 Austin TX 0078701 | `414, 6, 78701` |
| `Metropolitan Dental LLC` | 6th Ave **415** Austin TX 0078701 | `415, 6, 78701` |

All three produce the core name `metropolitan dental`. The first two also agree on the address numbers. The third keeps its conflicting house number so the model can weigh that evidence. This matters because macro F0.5 gives precision more weight than recall.

## From 97 million pairs to 8 million

1. **Find plausible matches.** Search within each country using TF-IDF on names and addresses, plus rare combinations of tokens. A transliteration table learned from training pairs helps match names across scripts.
2. **Rank the shortlist.** LightGBM scores 48 features, including how much the best match beats its nearest rival. Keep up to four candidates per incoming record with probability ≥ 0.003.
3. **Read both records together.** Two fine-tuned multilingual E5 cross-encoders compare each surviving pair. Average their logits, apply the sigmoid function, then blend that probability equally with LightGBM’s.
4. **Decide when to abstain.** Assign the highest-scoring business only if its blended score reaches **0.65**. The [validator](src/validate_outputs.py) checks that each record has at most one assignment and that every match came from the shortlist.

The LightGBM filter cut the test workload from **97,367,233 to 8,198,175 pairs**. That’s **91.6% fewer** comparisons for the neural models. On held-out training folds, retrieval recall went from 98.19% to 98.05%, a drop of just 0.14 percentage points.

<details>
<summary><strong>See the pipeline and output distributions</strong></summary>

![Pipeline from country-specific retrieval through the final blend](docs/pipeline.png)

![Distribution of matched records and shortlisted candidates per reference business](docs/output_distribution.png)

</details>

## What moved the leaderboard

![Public macro F0.5 by submission. Baseline 0.9675, rare keys 0.971101, graph stacker 0.972976, DistilBERT 0.976471, final E5 blend ~0.98.](docs/progress.svg)

Our first submission scored **0.9675**. The final E5 blend scored **~0.98 macro F0.5** on the public leaderboard. We were in the top 500 after 48 hours and finished in the **top 1,000** at 72 hours.

**Why I left out the graph model.** It had the strongest local validation score, yet scored only 0.972976 publicly. Our validation sample kept all records for each sampled business but only a quarter of the distracting records. That made false matches easier to avoid locally. The simpler blend held up better on the leaderboard.

[Read the error analysis and experiment results](docs/methodology.md#5-results-and-error-analysis)

## Run it locally

**[Try the example](examples/compare_records.py)** with Python 3.11+ from the repository root. It runs the real normalization code on the three rows above. It needs no challenge data, trained weights or GPU.

```bash
python3 -m pip install anyascii==0.3.3
python3 examples/compare_records.py
```

**Run the 11 tests** for normalization, scoring, decoding and output validation.

```bash
python3 -m pip install numpy pandas anyascii==0.3.3
python3 tests/test_pipeline.py
```

<details>
<summary><strong>Train the full pipeline with the challenge data</strong></summary>

Use a clean Linux environment with Python 3.11+, a CUDA GPU and authorized access to the competition files. Follow the [dataset layout and setup guide](docs/reproduction.md) first. The first training run downloads `intfloat/multilingual-e5-small`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
bash run.sh dataset
```

The competition run took about nine hours on an 8-vCPU, 64 GB machine for retrieval and LightGBM, two hours on two T4 GPUs for the cross-encoders and three minutes on CPU for the final blend.

The runner writes `output/candidate_pairs.tsv` and `output/matching_results.tsv`, then validates them. The competition data, model checkpoints and submission files are excluded from this repository.

</details>

---

**Sun Thunders** · [Aditya Nadhediya](https://github.com/Adityacoderx) · [Portfolio](https://aditya-nadhediya-personalportfolio.netlify.app) · [LinkedIn](https://www.linkedin.com/in/adityanadhediya/)
