#!/usr/bin/env bash
# Route (e), HARF vocabulary extension (PREREGISTRATION.md §5.4, H4). Run from the bundle root.
# Qwen2.5-1.5B on GPU 0 and Llama-3.2-1B on GPU 1, in parallel. Results in $OUT.
set -uo pipefail
OUT=${OUT:-/kaggle/working/route_e_out}
E_STEPS=${E_STEPS:-300}
EXTRA=${EXTRA:-}
mkdir -p "$OUT"
export PYTHONPATH="$PWD/src:$PWD/vendor"
FILTER="FutureWarning|return forward_call|output = func|it/s\]|warnings.warn"
python - <<'PY'
# one shared Urdu corpus for both models (FineWeb-2 urd_Arab, streamed once)
import json, os, sys
sys.path[:0] = ["src", "vendor"]
from xsu.harf_route import load_corpus
p = os.environ.get("OUT", "/kaggle/working/route_e_out") + "/urdu_corpus.jsonl"
if not os.path.exists(p):
    texts = load_corpus(None, 60000, 0)
    with open(p, "w", encoding="utf8") as f:
        for t in texts:
            f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
    print(f"corpus: {len(texts)} docs -> {p}")
PY
run () {  # gpu tag model
  CUDA_VISIBLE_DEVICES=$1 python -m xsu.harf_route --model "$3" --tag "$2" --adapter "adapters/$2/adapter" \
    --corpus "$OUT/urdu_corpus.jsonl" --out "$OUT/$2" --e_steps "$E_STEPS" $EXTRA 2>&1 \
    | grep --line-buffered -vE "$FILTER" > "$OUT/$2.log" || echo "FAILED $2"
  grep -E "^corpus|^extension|^prompt tokens|===|before|e0 |e1 |e2 |done in|Error" "$OUT/$2.log"
}
run 0 qwen25_1p5b Qwen/Qwen2.5-1.5B &
run 1 llama32_1b unsloth/Llama-3.2-1B &
wait
