import subprocess
# v2.1 quantization + format-matched relearning (PREREGISTRATION_v2.1.md).
CFG = 'EXTRA=""'
cmd = r'''
set -uo pipefail
pip install -q -U "transformers>=4.51" peft datasets "bitsandbytes>=0.46.1"
SH=$(find /kaggle/input -name run_v21.sh -print -quit)
rm -rf /kaggle/working/bundle
if [ -n "$SH" ]; then cp -r "$(dirname "$SH")" /kaggle/working/bundle
else Z=$(find /kaggle/input -name '*.zip' -print -quit); echo "zip: $Z"
  mkdir -p /kaggle/working/bundle && unzip -oq "$Z" -d /kaggle/working/bundle; fi
cd /kaggle/working/bundle && test -f run_v21.sh || { echo "BUNDLE NOT FOUND"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv
export ''' + CFG + r'''
OUT=/kaggle/working/out bash run_v21.sh
cd /kaggle/working && rm -rf out/corpus/*.jsonl && zip -qr results_v21.zip out && rm -rf bundle
'''
subprocess.run(["bash", "-c", cmd], check=False)
