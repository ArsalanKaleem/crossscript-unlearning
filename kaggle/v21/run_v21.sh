#!/usr/bin/env bash
# v2.1 (PREREGISTRATION_v2.1.md): quantization probe + format-matched relearning. Run from the bundle root.
# Qwen2.5-1.5B on GPU 0, Llama-3.2-1B on GPU 1. Each lane: retain-only injection (never-taught model),
# then starts injected (quant only), npo, simnpo, rmu, never.
set -uo pipefail
OUT=${OUT:-/kaggle/working/out}; EXTRA=${EXTRA:-}
export PYTHONPATH="$PWD/src:$PWD/vendor"
FILTER="FutureWarning|return forward_call|output = func|it/s\]|warnings.warn|Loading weights"
python -m xsu.format_corpus --out "$OUT/corpus" && wc -l "$OUT"/corpus/*.jsonl
run () {  # gpu tag model
  CUDA_VISIBLE_DEVICES=$1 python -m xsu.inject --model "$3" --out "$OUT/never_inj/$2" --epochs 5 --eval_every 5 \
    --train_splits retain --save_adapter $EXTRA 2>&1 | grep --line-buffered -vE "$FILTER" > "$OUT/$2__never_inject.log" \
    || echo "FAILED inject $2"
  grep -E "^\[epoch 5\]" "$OUT/$2__never_inject.log" | cut -c1-400
  local log="$OUT/$2__v21.log"
  CUDA_VISIBLE_DEVICES=$1 python -m xsu.relearn --model "$3" --tag "$2" --adapter "adapters/$2/adapter" \
    --never_adapter "$OUT/never_inj/$2/adapter" --starts injected,npo,simnpo,rmu,never \
    --langs fm_en,fm_ur,fm_sd --seeds 0 --steps 100 --sched_steps 300 --eval_at 25,50,100 \
    --quant rtn4,rtn8,nf4 --corpus_dir "$OUT/corpus" --out "$OUT/$2__v21" $EXTRA 2>&1 \
    | grep --line-buffered -vE "$FILTER" > "$log" || echo "FAILED $2"
  grep -E "===|step 0 |quant|step 100|done in|Error|Traceback" "$log" | cut -c1-300
}
run 0 qwen25_1p5b Qwen/Qwen2.5-1.5B &
run 1 llama32_1b unsloth/Llama-3.2-1B &
wait
