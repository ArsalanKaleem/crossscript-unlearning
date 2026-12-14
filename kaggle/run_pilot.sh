#!/usr/bin/env bash
# Pilot gate runs on one Kaggle T4. Called from the notebook cell in kaggle/README.md.
# v3 (2026-12-15): stem-disjoint data, 5 epochs (v2 plateaued by epoch 4), 3 models.
# Gemma-3 comes from Kaggle Models (kernel model source, licence accepted on Kaggle); Llama-3.2 from
# the ungated unsloth/Llama-3.2-1B copy. No HF token needed.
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
  if [ -f "$OUT/$tag/results.json" ] && grep -q '"epoch": 5,' "$OUT/$tag/results.json"; then
    echo "skip $tag (done)"; return; fi
  echo "=== $tag: $model $* ==="
  python -m xsu.inject --model "$model" --out "$OUT/$tag" --epochs 5 --eval_every 5 "$@" 2>&1 | tee "$OUT/$tag.log" || echo "FAILED $tag"
}
run qwen25_1p5b_joint Qwen/Qwen2.5-1.5B --save_adapter
run llama32_1b_joint unsloth/Llama-3.2-1B --save_adapter   # ungated Unsloth copy of the Meta base weights
run gemma3_1b_joint "$(local_or gemma-3-1b-pt google/gemma-3-1b-pt)" --no_amp --save_adapter   # fp32: Gemma-3 overflows in fp16
