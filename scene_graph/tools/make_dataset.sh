#!/bin/bash
# Capture the whole dataset: random rooms for train/val, the real home for test.
#   ./tools/make_dataset.sh [first_train_world]
cd "$(dirname "${BASH_SOURCE[0]}")/.." && source tools/ds_env.sh
F="${1:-0}"; LOG=datasets/home_seg; mkdir -p $LOG
python -u tools/capture_dataset.py --split train --first "$F" --worlds $((80 - F)) --per-world 18 > $LOG/capture_train.log 2>&1
python -u tools/capture_dataset.py --split val --worlds 12 --per-world 20 > $LOG/capture_val.log 2>&1
python -u tools/capture_dataset.py --split test --per-world 240 > $LOG/capture_test.log 2>&1
for s in train val test; do
  echo "$s: $(ls $LOG/images/$s | wc -l) images; $(tail -1 $LOG/capture_$s.log)"
  grep -E "skipped|failed|no images" $LOG/capture_$s.log
done
true
