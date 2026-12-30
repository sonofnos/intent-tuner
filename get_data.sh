#!/bin/sh
# Banking77 (PolyAI, CC BY 4.0).
set -eu
mkdir -p data
for f in train test; do
  curl -sSfL --retry 4 -o "data/$f.csv" \
    "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/$f.csv"
done
