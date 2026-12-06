#!/usr/bin/env python3
"""Assemble OCR-KEV.pyz from public sources and check every file against manifest.json.

usage: python build.py [OUT.pyz]     (needs huggingface_hub; downloads about 3.6 GB)
"""
import hashlib
import json
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
KEV_SRC = ("jaredpalmer/kev", "556167b5b151152cb4101629e25d883e9ead5094")
HF = {  # asset folder -> (Hugging Face repo, revision)
    "base/": ("Qwen/Qwen3.5-0.8B-Base", "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"),
    "checkpoint/": ("jaredpalmer/kev-0.8b", "9a45d25eb2ab761841196625383fa1dff0e56c1e"),
    "ocr/": ("Lucasgitguy-co/Xiaomi-OCR-0-Mirage", "b8cca5412d8e1359cefe8e635898aeef05bec88a"),
    "trained-checkpoint/": ("Lucasgitguy-co/OCR-KEV", "main"),
}


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(name, dest):
    if name in ("cloud.py", "pipeline.py"):
        shutil.copyfile(HERE / name, dest)
    elif name.startswith("project/"):
        repo, rev = KEV_SRC
        url = f"https://raw.githubusercontent.com/{repo}/{rev}/{name.removeprefix('project/')}"
        with urllib.request.urlopen(url) as r, open(dest, "wb") as out:
            shutil.copyfileobj(r, out)
    else:
        prefix = next(p for p in HF if name.startswith(p))
        repo, rev = HF[prefix]
        shutil.copyfile(hf_hub_download(repo, name.removeprefix(prefix), revision=rev), dest)


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "OCR-KEV.pyz").resolve()
    meta = json.loads((HERE / "manifest.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        for name, checksum in meta["files"].items():
            dest = Path(tmp) / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            fetch(name, dest)
            if name in ("cloud.py", "pipeline.py"):
                meta["files"][name] = sha(dest)  # local code: record its current hash
            elif sha(dest) != checksum:
                raise SystemExit(f"checksum mismatch: {name}")
            print("ok", name)
        with zipfile.ZipFile(out, "w", allowZip64=True) as z:
            z.write(HERE / "__main__.py", "__main__.py")
            z.write(HERE / "pipeline.py", "pipeline.py")
            z.writestr("manifest.json", json.dumps(meta, sort_keys=True))
            for name in meta["files"]:
                z.write(Path(tmp) / name, "assets/" + name)
    print("built", out)


if __name__ == "__main__":
    main()
