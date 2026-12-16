import subprocess
# What this kernel version runs (edited per push; logged in PREREGISTRATION.md §8):
CFG = 'LANE0="qwen25_1p5b:en,ur" LANE1="qwen25_1p5b:all"'
cmd = r'''
set -uo pipefail
pip install -q -U "transformers>=4.51" peft
find /kaggle/input -maxdepth 4 | head -30
SH=$(find /kaggle/input -path '*xsu-pilot-bundle*' -path '*kaggle/run_unlearn.sh' -print -quit)
rm -rf /kaggle/working/bundle
if [ -n "$SH" ]; then cp -r "$(dirname "$(dirname "$SH")")" /kaggle/working/bundle
else Z=$(find /kaggle/input -path '*xsu-pilot-bundle*' -name '*.zip' -print -quit); echo "zip: $Z"
  mkdir -p /kaggle/working/bundle && unzip -oq "$Z" -d /kaggle/working/bundle; fi
cd /kaggle/working/bundle && ls && test -f kaggle/run_unlearn.sh || { echo "BUNDLE NOT FOUND"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv
export ''' + CFG + r'''
OUT=/kaggle/working/out bash kaggle/run_unlearn.sh
cd /kaggle/working && zip -qr results_unlearn.zip out && rm -rf bundle
'''
subprocess.run(["bash", "-c", cmd], check=False)
