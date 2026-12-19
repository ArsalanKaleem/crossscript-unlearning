#!/usr/bin/env bash
# v2 cross-lingual relearning (PREREGISTRATION_v2.md). Run from the bundle root.
# JOB=unlearned: starts npo,simnpo,rmu.  JOB=never: retain-only injection, then start "never".
# Qwen2.5-1.5B on GPU 0, Llama-3.2-1B on GPU 1. SEEDS e.g. "0" or "1,2".
# JOB=qwen_split: Qwen only, STARTS0 on GPU 0 and STARTS1 on GPU 1 (re-run of starts a crashed session missed).
set -uo pipefail
OUT=${OUT:-/kaggle/working/out}; JOB=${JOB:-unlearned}; SEEDS=${SEEDS:-0}; EXTRA=${EXTRA:-}
mkdir -p "$OUT/corpus"
export PYTHONPATH="$PWD/src:$PWD/vendor"
FILTER="FutureWarning|return forward_call|output = func|it/s\]|warnings.warn|Loading weights"
python - <<'PY'
import json, os, sys, time
sys.path[:0] = ["src", "vendor"]
from xsu.relearn import load_corpus_lang
d = os.environ.get("OUT", "/kaggle/working/out") + "/corpus"
stats = {}
for lang in ("en", "ur", "sd"):
    p = f"{d}/corpus_{lang}.jsonl"
    if not os.path.exists(p):
        t0 = time.time(); texts, seen = load_corpus_lang(lang, 30000, 0)
        with open(p, "w", encoding="utf8") as f:
            for t in texts:
                f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
        stats[lang] = {"docs": len(texts), "scanned": seen, "chars": sum(map(len, texts)), "sec": round(time.time() - t0)}
        print(f"corpus {lang}: {stats[lang]}", flush=True)
json.dump(stats, open(f"{d}/corpus_stats.json", "w"), indent=1)
PY
run () {  # gpu tag model
  local log="$OUT/$2__$JOB.log"
  if [ "$JOB" = "never" ]; then
    CUDA_VISIBLE_DEVICES=$1 python -m xsu.inject --model "$3" --out "$OUT/never_inj/$2" --epochs 5 --eval_every 5 \
      --train_splits retain --save_adapter $EXTRA 2>&1 | grep --line-buffered -vE "$FILTER" > "$OUT/$2__never_inject.log" \
      || echo "FAILED inject $2"
    grep -E "^\[epoch 5\]" "$OUT/$2__never_inject.log" | cut -c1-400
    ARGS="--starts never --never_adapter $OUT/never_inj/$2/adapter"
  elif [ -n "${4:-}" ]; then
    ARGS="--starts $4"; log="$OUT/$2__${JOB}_$4.log"
  else
    ARGS="--starts npo,simnpo,rmu"
  fi
  CUDA_VISIBLE_DEVICES=$1 python -m xsu.relearn --model "$3" --tag "$2" --adapter "adapters/$2/adapter" $ARGS \
    --seeds "$SEEDS" --corpus_dir "$OUT/corpus" --out "$OUT/$2__$JOB${4:+_$4}" $EXTRA 2>&1 \
    | grep --line-buffered -vE "$FILTER" > "$log" || echo "FAILED $2"
  grep -E "===|step 0 |step 300|done in|Error|Traceback" "$log" | cut -c1-300
}
if [ "$JOB" = "qwen_split" ]; then
  run 0 qwen25_1p5b Qwen/Qwen2.5-1.5B "$STARTS0" &
  run 1 qwen25_1p5b Qwen/Qwen2.5-1.5B "$STARTS1" &
else
  run 0 qwen25_1p5b Qwen/Qwen2.5-1.5B &
  run 1 llama32_1b unsloth/Llama-3.2-1B &
fi
wait
