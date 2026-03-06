#!/bin/bash
# Delete *_raw_failed.txt under vlm_scores/gemini when the corresponding .json exists.
# Run from filter_test: ./temp/clean_raw_failed_when_success.sh

set -e
FILTER_TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="$FILTER_TEST_DIR/vlm_scores/gemini"
cd "$ROOT"
count=0
for f in */*_raw_failed.txt; do
  [ -e "$f" ] || break
  dir="${f%/*}"
  base="${f#*/}"
  base="${base%_raw_failed.txt}"
  if [ -f "$dir/$base.json" ]; then
    rm "$dir/${base}_raw_failed.txt"
    echo "removed '$dir/${base}_raw_failed.txt'"
    count=$((count + 1))
  fi
done
echo "Done. Removed $count file(s)."
