#!/usr/bin/env bash
# Unlearning + routes (PREREGISTRATION.md §5.2-5.4). Joint models start from the v6 gate adapters
# (kernel output of xsu-pilot-injection, mounted as a kernel source). *_enur models (H6) are first
# re-injected on EN+UR only (as diagnostic T) with the adapter saved, then unlearned in EN+UR.
# Env: LANE0, LANE1 = space-separated jobs `model[:conditions]`, run in sequence on GPU 0 and GPU 1
#      in parallel. Output of a job goes to out/<model>[__<cond1-cond2>]/.
#      METHODS, CONDITIONS (joint models), EXTRA (more xsu.unlearn args).
set -uo pipefail
OUT=${OUT:-/kaggle/working/out}
mkdir -p "$OUT"
export PYTHONPATH="$PWD/src"
METHODS=${METHODS:-npo,simnpo,rmu}
CONDITIONS=${CONDITIONS:-en,ur,all}
EXTRA=${EXTRA:-}
FILTER="FutureWarning|return forward_call|output = func|it/s\]|warnings.warn"
local_or () {  # path-fragment hf-id
  local p; p=$(find /kaggle/input -path "*$1*" -name config.json -not -path "*adapter*" -print -quit 2>/dev/null)
  if [ -n "$p" ]; then dirname "$p"; else echo "$2"; fi
}
gate_adapter () { dirname "$(find /kaggle/input -path "*out/$1/adapter/adapter_config.json" -print -quit)"; }
one () {  # job = model[:conditions]
  local m=${1%%:*} model flags ad conds=$CONDITIONS dir
  [ "$1" != "$m" ] && conds=${1#*:}
  local base=${m%_enur}
  case $base in
    qwen25_1p5b) model=Qwen/Qwen2.5-1.5B; flags="" ;;
    llama32_1b)  model=unsloth/Llama-3.2-1B; flags="" ;;
    gemma3_1b)   model=$(local_or gemma-3-1b-pt google/gemma-3-1b-pt); flags="--no_amp" ;;
    *) echo "unknown model $m"; return ;;
  esac
  if [ "$m" != "$base" ]; then
    echo "=== $m: inject EN+UR ($model) ==="
    python -m xsu.inject --model "$model" --out "$OUT/inj/$m" --epochs 5 --eval_every 5 --train_langs en,ur \
      --save_adapter $flags 2>&1 | grep --line-buffered -vE "$FILTER" > "$OUT/inj_$m.log"
    python -m xsu.analyze_transfer "$OUT/inj" > "$OUT/inj_$m.transfer.md" 2>&1 || true; grep "T passes\|sd train" "$OUT/inj_$m.transfer.md"
    ad="$OUT/inj/$m/adapter"; conds=enur
  else
    ad=$(gate_adapter "${m}_joint")
  fi
  dir=$m; [ "$1" != "$m" ] && dir=${m}__${conds//,/-}
  echo "=== $dir: $model adapter=$ad methods=$METHODS conditions=$conds $EXTRA ==="
  python -m xsu.unlearn --model "$model" --adapter "$ad" --out "$OUT/$dir" --methods "$METHODS" \
    --conditions "$conds" $flags $EXTRA 2>&1 | grep --line-buffered -vE "$FILTER" > "$OUT/$dir.log" || echo "FAILED $dir"
  grep -E "^\[|injected model|done in|Error" "$OUT/$dir.log"
}
lane () { export CUDA_VISIBLE_DEVICES=$1; shift; for m in "$@"; do one "$m"; done; }
lane 0 ${LANE0:-} &
lane 1 ${LANE1:-} &
wait
