import subprocess
# v2 relearning (PREREGISTRATION_v2.md). Edited per push; logged in its §8.
CFG = 'JOB="qwen_split" STARTS0="simnpo" STARTS1="rmu" SEEDS="0"'
cmd = r'''
set -uo pipefail
pip install -q -U "transformers>=4.51" peft datasets
SH=$(find /kaggle/input -name run_relearn.sh -print -quit)
rm -rf /kaggle/working/bundle
if [ -n "$SH" ]; then cp -r "$(dirname "$SH")" /kaggle/working/bundle
else Z=$(find /kaggle/input -name '*.zip' -print -quit); echo "zip: $Z"
  mkdir -p /kaggle/working/bundle && unzip -oq "$Z" -d /kaggle/working/bundle; fi
cd /kaggle/working/bundle && test -f run_relearn.sh || { echo "BUNDLE NOT FOUND"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv
export ''' + CFG + r'''
OUT=/kaggle/working/out bash run_relearn.sh
cd /kaggle/working && rm -rf out/corpus/*.jsonl out/never_inj/*/adapter/*.safetensors && zip -qr results_relearn.zip out && rm -rf bundle
'''
subprocess.run(["bash", "-c", cmd], check=False)
