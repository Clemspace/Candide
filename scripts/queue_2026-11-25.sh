#!/usr/bin/env bash
# Overnight queue, 2026-11-25. Run from the repo root inside tmux, in the candide env:
#   tmux new -s queue
#   conda activate candide && bash scripts/queue_2026-11-25.sh
# Each job logs to logs/2026-11-25/<job>.log and writes into results/2026-11-25/.
# A failed job does not stop the queue; the summary at the end lists exit codes.
set -u
export PYTHONPATH=.
DAY=2026-11-25
R=results/$DAY; L=logs/$DAY; mkdir -p "$R/pos_table" "$L"
F=${F:-$HOME/data/FreEMlpm}
TOK=/data/pretrain_candide/tokenizer_v2g/tokenizer.json
B48=runs/full/candide-v2g-224m-branch48k/checkpoints/final.pt
FULL=runs/full/candide-v2g-224m/checkpoints/final.pt
ENC=runs/enc/candide-encoder-v2g-qk/checkpoints/final.pt
UNTRAINED=runs/enc/untrained_v2g_qk.pt
VAL=/data/pretrain_candide/testsets/val_v2g.jsonl
VOL17=/data/pretrain_candide/extracted_enc/encyclopedie/ENC_volume17.txt
OVERLAP=results/2026-11-17/overlap_freem.json
declare -a DONE

run() {  # run <name> <command...>
  local name=$1; shift
  echo "[$(date '+%a %H:%M')] start $name"
  "$@" > "$L/$name.log" 2>&1
  local rc=$?
  echo "[$(date '+%a %H:%M')] end   $name (exit $rc)"
  DONE+=("$rc  $name")
}

# 1. Decoder, claim A: bits per byte on the held-out set (by sub-corpus) and on vol. 17
score() {  # score <name> <model args...>
  local name=$1; shift
  run "bpb_${name}_val"   python scripts/score_text.py "$@" --jsonl "$VAL" --group-by subcorpus --out "$R/bpb_${name}_val"
  run "bpb_${name}_enc17" python scripts/score_text.py "$@" --files "$VOL17" --out "$R/bpb_${name}_enc17"
}
score candide_b48k  --model candide --checkpoint "$B48"  --tokenizer "$TOK"
score candide_full  --model candide --checkpoint "$FULL" --tokenizer "$TOK"
score gptfr_small   --model hf:asi/gpt-fr-cased-small

# 2. Memorization probe on the two release candidates
run memprobe python scripts/memorization_probe.py --shards /data/pretrain_candide/shards_v2g \
    --run b48k="$B48" --run full="$FULL" --per-bucket 300 --out "$R/memprobe_v2g.json"

# 3. Encoder paper table: 4 models x 2 protocols x 3 seeds
for seed in 1 2 3; do
  for spec in "final:candide:$ENC" "untrained:candide:$UNTRAINED" \
              "dalembert:hf:pjox/dalembert" "camembert:hf:almanach/camembert-base"; do
    tag=${spec%%:*}; model=${spec#*:}
    for proto in "published:5e-6:10" "quick:3e-5:3"; do
      p=${proto%%:*}; rest=${proto#*:}; lr=${rest%%:*}; ep=${rest#*:}
      run "pos_${tag}_${p}_s${seed}" python scripts/pos_freem.py --model "$model" --tokenizer "$TOK" \
          --train "$F/Models/Train_4/training_data/train/pos_full.tsv" \
          --dev "$F/Models/Train_4/training_data/dev/pos_full.tsv" --test-root "$F/Data_outOfDomain" \
          --overlap "$OVERLAP" --lr "$lr" --epochs "$ep" --seed "$seed" \
          --out "$R/pos_table/${tag}_${p}_s${seed}.json"
    done
  done
done
run pos_summary python scripts/pos_summary.py "$R"/pos_table/*.json --overlap "$OVERLAP" \
    --out "$R/pos_table/summary.json"

# 4. CroissantLLM last: the slowest
score croissant_base --model hf:croissantllm/CroissantLLMBase

echo; echo "== exit codes"; printf '%s\n' "${DONE[@]}"
