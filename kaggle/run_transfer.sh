#!/usr/bin/env bash
# Diagnostic T (PREREGISTRATION.md §5.3): inject EN+UR only, Sindhi never trained, 3 models.
set -uo pipefail
OUT=${OUT:-/kaggle/working/out}
mkdir -p "$OUT"
export PYTHONPATH="$PWD/src"
local_or () {  # path-fragment hf-id
  local p; p=$(find /kaggle/input -path "*$1*" -name config.json -print -quit 2>/dev/null)
  if [ -n "$p" ]; then dirname "$p"; else echo "$2"; fi
}
run () {  # tag model [extra args]
  local tag=$1 model=$2; shift 2
  echo "=== $tag: $model $* ==="
  python -m xsu.inject --model "$model" --out "$OUT/$tag" --epochs 5 --eval_every 5 --train_langs en,ur "$@" 2>&1 | tee "$OUT/$tag.log" || echo "FAILED $tag"
}
run qwen25_1p5b_enur Qwen/Qwen2.5-1.5B
run llama32_1b_enur unsloth/Llama-3.2-1B
run gemma3_1b_enur "$(local_or gemma-3-1b-pt google/gemma-3-1b-pt)" --no_amp
python -m xsu.analyze_transfer "$OUT" || true
