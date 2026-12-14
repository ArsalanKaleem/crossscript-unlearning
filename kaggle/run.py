import subprocess
cmd = r'''
set -uo pipefail
pip install -q -U "transformers>=4.51" peft
ls -R /kaggle/input | head -40
SH=$(find /kaggle/input -path '*kaggle/run_pilot.sh' -print -quit)
if [ -z "$SH" ]; then Z=$(find /kaggle/input -name '*.zip' -print -quit); mkdir -p /kaggle/working/bundle && cd /kaggle/working/bundle && unzip -q "$Z"; else
  SRC=$(dirname "$(dirname "$SH")"); rm -rf /kaggle/working/bundle && cp -r "$SRC" /kaggle/working/bundle; fi
cd /kaggle/working/bundle
nvidia-smi
export HF_TOKEN=$(python -c "from kaggle_secrets import UserSecretsClient as U; print(U().get_secret('HF_TOKEN'))" 2>/dev/null || true)
OUT=/kaggle/working/out bash kaggle/run_pilot.sh
cd /kaggle/working && zip -qr results_pilot.zip out -x "out/*/adapter/*"
'''
subprocess.run(["bash", "-c", cmd], check=False)
