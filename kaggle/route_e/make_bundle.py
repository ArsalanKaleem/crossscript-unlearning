"""Build route_e_bundle.zip: everything a collaborator needs to run route (e) on Kaggle.

    python kaggle/route_e/make_bundle.py [--harf C:/Projects/harf] [--adapters runs/gate_adapters/out]
"""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--harf", default="C:/Projects/harf")
ap.add_argument("--adapters", default=str(root / "runs/gate_adapters/out"))
ap.add_argument("--out", default=str(root / "kaggle/route_e/route_e_bundle.zip"))
a = ap.parse_args()

files = {}
for p in (root / "src/xsu").glob("*.py"):
    files[f"src/xsu/{p.name}"] = p
for p in (root / "data/multiscript").glob("*"):
    files[f"data/multiscript/{p.name}"] = p
files["data/route_e_plan.json"] = root / "data/route_e_plan.json"
files["PREREGISTRATION.md"] = root / "PREREGISTRATION.md"
files["run_route_e.sh"] = root / "kaggle/route_e/run_route_e.sh"
files["README_COLLABORATOR.md"] = root / "kaggle/route_e/README_COLLABORATOR.md"
harf = Path(a.harf) / "src/harf"
for p in harf.rglob("*.py"):
    files[f"vendor/harf/{p.relative_to(harf).as_posix()}"] = p
manifest = {}
for tag in ("qwen25_1p5b", "llama32_1b"):
    d = Path(a.adapters) / f"{tag}_joint/adapter"
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        files[f"adapters/{tag}/adapter/{name}"] = d / name
        manifest[f"adapters/{tag}/adapter/{name}"] = hashlib.sha256((d / name).read_bytes()).hexdigest()
for k, p in files.items():
    if p.suffix == ".sh" and b"\r\n" in p.read_bytes():
        raise SystemExit(f"CRLF line endings in {p}")
with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
    for k, p in sorted(files.items()):
        z.write(p, k)
    z.writestr("SHA256_adapters.json", json.dumps(manifest, indent=1))
print(f"{len(files)} files -> {a.out} ({Path(a.out).stat().st_size / 1e6:.1f} MB)")
