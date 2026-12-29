#!/bin/bash
# Builds tables/ again from results/. usage: scripts/rebuild_tables.sh <folder "tables" of the paper's LaTeX source, arXiv 2604.10531>
set -e
cd "$(dirname "$0")/.."; T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
python3 scripts/summarize_all.py results "$1" tables/paper_scores.csv tables/paper_ppi.csv "$T" > "$T/log.txt"
cp "$T/averages.csv" tables/model_average.csv; cp "$T/per_dataset_all.csv" tables/per_dataset.csv; cp "$T/paired.csv" tables/paired_comparisons.csv; cp "$T/all_scores.csv" tables/all_scores_long.csv
echo "tables/ written"
