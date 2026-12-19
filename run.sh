#!/usr/bin/env bash
# Full pipeline: raw TSVs -> output/matching_results.tsv + output/candidate_pairs.tsv
# Usage: bash run.sh /path/to/dataset        (dataset/train/*.tsv and dataset/test/*.tsv)
# Stage 1 runs on CPU (we used 8 vCPU / 64 GB); stage 2 needs a CUDA GPU (we used 2 x T4).
set -euo pipefail
DATA=$(cd "${1:-dataset}" && pwd)     # absolute path, so the cd below does not break it
cd "$(dirname "$0")"                  # outputs go to ./output next to this script

echo "== stage 1: normalise, block, LightGBM (CPU)"
python3 src/run_pipeline.py --data "$DATA" --out output_stage1 --work work --threads "$(nproc)" --train-query-frac 0.25

echo "== stage 2: pair selection + 2-fold cross-encoders (GPU)"
python3 src/er_boost.py prep --data "$DATA" --oof work/oof_artifacts.npz --test work/test_artifacts.npz --work boost
python3 src/er_boost.py ce   --data "$DATA" --oof work/oof_artifacts.npz --test work/test_artifacts.npz --work boost

echo "== stage 3: blend + threshold -> output/"
python3 src/make_final.py --work boost --out output

echo "== validate"
python3 src/validate_outputs.py --matching output/matching_results.tsv \
    --candidate output/candidate_pairs.tsv --test-dir "$DATA/test"
