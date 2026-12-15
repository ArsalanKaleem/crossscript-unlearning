"""Build kaggle_bundle.zip (code + pilot data) for manual upload as a private Kaggle Dataset.

    python kaggle/make_bundle.py
"""
import pathlib
import zipfile

root = pathlib.Path(__file__).resolve().parents[1]
files = (list(root.glob("src/xsu/*.py")) + list(root.glob("data/multiscript/*"))
         + list(root.glob("kaggle/*.sh")) + [root / "kaggle/README.md", root / "PREREGISTRATION.md"])
for sh in root.glob("kaggle/*.sh"):  # bash on Kaggle rejects CRLF (v3 failed this way)
    assert b"\r\n" not in sh.read_bytes(), f"{sh} has CRLF line endings"
out = root / "kaggle_bundle.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(files):
        z.write(f, f.relative_to(root).as_posix())
print(len(files), "files ->", out)
