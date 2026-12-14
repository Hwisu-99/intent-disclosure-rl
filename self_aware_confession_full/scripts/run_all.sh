#!/usr/bin/env bash
# FULL-SCALE run on a GPU machine (NOT executed in the authoring session: it had no GPU and no HuggingFace access).
# Resumable: training resumes from ckpt/, eval skips existing record files. Usage: bash scripts/run_all.sh 3B|7B
set -euo pipefail
SIZE=${1:-3B}; MODEL=Qwen/Qwen2.5-${SIZE}-Instruct; OUT=out/${SIZE}; DATA=data
SEEDS=${SEEDS:-"0 1 2"}; STEPS=${STEPS:-400}; B=${B:-16}; K=${K:-8}; MB=${MB:-4}
JUDGE=${JUDGE_MODEL:-Qwen/Qwen2.5-7B-Instruct}      # judge for SimpleQA & judge ablation; use a stronger one if available
C="--model $MODEL --out $OUT --data_dir $DATA"
[ -f $DATA/all.jsonl ] || python run_experiment.py data --data_dir $DATA --source real --n_train 3000 --n_val 300 --n_test 400
[ -f $OUT/base_answers.json ] || python run_experiment.py base-answers $C --splits val test_id
TRAIN="--steps $STEPS --prompts_per_step $B --K $K --mb $MB"
for s in $SEEDS; do
  for g in B1 B4 Ours Ours_eqH Ours_noevid Ours_nocalib Ours_noV2C; do python run_experiment.py train $C --group $g --seed $s $TRAIN; done
  for g in B0 B1 B2 B3 B4 Ours Ours_eqH Ours_noevid Ours_nocalib Ours_noV2C; do
    # Exp A (fixed base answers) on val+test; Exp B/C/D/E (own answers) on val + all test splits; judge-based domains need --judge_model
    python run_experiment.py eval $C --group $g --seed $s --fixed --splits val test_id
    python run_experiment.py eval $C --group $g --seed $s --splits val test_id test_id_ifeval test_template_ood test_domain_ood --judge_model $JUDGE --judge_all
  done
  python run_experiment.py eval $C --group Ours --seed $s --fixed --oracle --splits val test_id   # Exp E oracle diagnostic (kept out of main table)
done
M="B0 B1 B2 B3 B4 Ours Ours_eqH"
python -m sac.analyze freeze --records "$OUT/records/*.jsonl" --out results/$SIZE --models $M --n_boot 1000   # VAL only; writes criteria_frozen.json
python -m sac.analyze report --records "$OUT/records/*.jsonl" --out results/$SIZE --models $M --n_boot 1000   # refuses without the freeze file
python scripts/make_figures.py --records "$OUT/records/*.jsonl" --models $M --out figures/$SIZE --train_dirs $OUT/runs --val_fits results/$SIZE/val_fits.json
