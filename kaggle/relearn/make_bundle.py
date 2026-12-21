"""Build relearn_bundle.zip for the v2 relearning notebooks (PREREGISTRATION_v2.md).

    python kaggle/relearn/make_bundle.py [--harf C:/Projects/harf] [--adapters runs/gate_adapters/out]
"""
import argparse
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--harf", default="C:/Projects/harf")
ap.add_argument("--adapters", default=str(root / "runs/gate_adapters/out"))
ap.add_argument("--out", default=str(root / "kaggle/relearn/relearn_bundle.zip"))
a = ap.parse_args()
files = {f"src/xsu/{p.name}": p for p in (root / "src/xsu").glob("*.py")}
files |= {f"data/multiscript/{p.name}": p for p in (root / "data/multiscript").glob("*")}
files["data/route_e_plan.json"] = root / "data/route_e_plan.json"
files["data/source/entities.jsonl"] = root / "data/source/entities.jsonl"   # v2.1 format corpus
files["PREREGISTRATION_v2.md"] = root / "PREREGISTRATION_v2.md"
files["run_relearn.sh"] = root / "kaggle/relearn/run_relearn.sh"
files["run_v21.sh"] = root / "kaggle/v21/run_v21.sh"       # v2.1
files["PREREGISTRATION_v2.1.md"] = root / "PREREGISTRATION_v2.1.md"
harf = Path(a.harf) / "src/harf"
files |= {f"vendor/harf/{p.relative_to(harf).as_posix()}": p for p in harf.rglob("*.py")}
for tag in ("qwen25_1p5b", "llama32_1b"):
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        files[f"adapters/{tag}/adapter/{name}"] = Path(a.adapters) / f"{tag}_joint/adapter/{name}"
for sh in ("run_relearn.sh", "run_v21.sh"):
    if b"\r\n" in files[sh].read_bytes():
        raise SystemExit(f"CRLF in {sh}")
with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
    for k, p in sorted(files.items()):
        z.write(p, k)
print(f"{len(files)} files -> {a.out} ({Path(a.out).stat().st_size / 1e6:.1f} MB)")
