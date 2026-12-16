#!/usr/bin/env bash
# run_week.sh  -  this week's FLUX.2 runs, in priority order.
#
# Run from the exploration_rope folder, after copying in:
#   null_test.py, word_anchor.py, roll_grid.py, and the updated shift_experiment.py (adds --small)
# Every generation script skips images that already exist, so you can stop this file and rerun it.
# About 960 images at 1024px, 50 steps. Time the first few; if it's too slow, use --seeds 0 1 2.
set -euo pipefail
mkdir -p results/logs
SEEDS="0 1 2 3 4 5"                 # same seeds as your main shift conditions (n = 48 per condition)

# ---- 0. sanity, a few minutes: nothing should change when every position moves together
python null_test.py --model flux2 2>&1 | tee results/logs/null_flux2.log

# ---- 1. per-word anchor: does moving one word's position move that object?
#      Each run: the subject word moved vs the same number of padding tokens moved (control).
#      Three targets, so you can check the object follows the direction: down only, right only, both.
for T in "48 0" "0 48" "48 48"; do
  python word_anchor.py --target $T --seeds $SEEDS 2>&1 | tee -a results/logs/word.log
done
#      Timing: the same move, but only while sigma > 0.95 (compare with "hw+32 early")
python word_anchor.py --target 48 48 --early --seeds $SEEDS 2>&1 | tee -a results/logs/word.log

# ---- 2. noise roll: 2 x 2 grid (shift on/off x roll on/off), at two distances
python roll_grid.py --delta 32 --seeds $SEEDS 2>&1 | tee -a results/logs/roll.log
python roll_grid.py --delta 16 --seeds $SEEDS 2>&1 | tee -a results/logs/roll.log

# ---- 3. the curve: hw+4, hw+8, and negative shifts that put the text anchor inside the image
#      (adds to results/shift_flux2; the existing images are skipped)
python shift_experiment.py flux2 --small 2>&1 | tee results/logs/shift_small.log

# ---- 4. measure everything (OWLv2 subject centres; tables saved as text, plots in slides/)
python measure_shift.py flux2_word | tee results/measure_flux2_word.txt
python measure_shift.py flux2_roll | tee results/measure_flux2_roll.txt
python measure_shift.py flux2      | tee results/measure_flux2_all.txt   # also measures the band runs