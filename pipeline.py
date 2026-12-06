"""OCR → KEV → local full-text search."""
import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import zipfile

DRIVE = Path.home() / "OCR-KEV"
ARCHIVE = Path(sys.argv[0]).resolve()
OCR_ID = "Lucasgitguy-co/Xiaomi-OCR-0-Mirage"
OCR_REV = "b8cca5412d8e1359cefe8e635898aeef05bec88a"
BASE = "Qwen/Qwen3.5-0.8B-Base"
BASE_REV = "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"
LABELS = ("letter", "form", "email", "handwritten", "advertisement", "scientific report",
          "scientific publication", "specification", "file folder", "news article",
          "budget", "invoice", "presentation", "questionnaire", "resume", "memo")
FORMATS = {".pdf", ".tif", ".tiff", ".jpg", ".jpeg", ".png", ".webp", ".bmp"}
LOCAL_DEPS = ["torch==2.14.0", "torchvision==0.29.0", "transformers==5.17.0",
              "peft==0.21.3", "accelerate", "pydantic>=2", "pillow"]


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest():
    with zipfile.ZipFile(ARCHIVE) as z:
        return json.loads(z.read("manifest.json"))


def cache_assets(meta):
    cache = Path.home() / "Library/Caches/ocr-kev"
    key = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    dest = cache / key
    if dest.is_dir():
        return dest
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as tmp, zipfile.ZipFile(ARCHIVE) as z:
        stage = Path(tmp) / "assets"
        for name, checksum in meta["files"].items():
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with z.open("assets/" + name) as src, path.open("wb") as out:
                shutil.copyfileobj(src, out, 4 << 20)
            if digest(path) != checksum:
                raise ValueError(f"Corrupt bundled file: {name}")
        try:
            stage.rename(dest)
        except OSError:
            if not dest.is_dir():
                raise
    return dest


def choice(text, label=None):
    question = {"type": "choice", "criteria": dict.fromkeys(LABELS),
                "instructions": "Which document type best describes this page?"}
    if label is not None:
        question["label"] = label
    return {"state": text, "questions": {"document_type": question}}


def read_rvl_pages(snapshot):
    """Read converted RVL-CDIP train shards, whose Arrow metadata is optional."""
    import pyarrow.parquet as pq

    shards = sorted(snapshot.glob("*/train/*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No training Parquet shards in {snapshot}")
    for shard in shards:
        table = pq.read_table(shard, columns=["label", "image"])
        metadata = table.schema.metadata or {}
        info = json.loads(metadata.get(b"huggingface", b"{}")).get("info") or {}
        feature = (info.get("features") or {}).get("label") or {}
        # LABELS is the published RVL-CDIP numeric ID order. A shard can supply its own order.
        names = feature.get("names")
        if names is None:
            names = LABELS
        else:
            names = tuple(name.strip().lower().replace("_", " ") for name in names)
            if len(names) != len(LABELS) or set(names) != set(LABELS):
                raise ValueError(f"{shard}: invalid RVL-CDIP class names")
        for index, row in enumerate(table.to_pylist()):
            label = row["label"]
            if type(label) is not int or not 0 <= label < len(names):
                raise ValueError(f"{shard}, row {index}: invalid class ID {label!r}")
            image = row["image"]
            data = image.get("bytes") if isinstance(image, dict) else image
            if not isinstance(data, bytes) or not data:
                raise ValueError(f"{shard}, row {index}: missing image bytes")
            yield data, names[label]


class OCR:
    def __init__(self, path, device, boxes=False):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        sys.path.insert(0, str(path))
        import mirage_ocr
        self.helper = mirage_ocr
        self.device = device
        self.boxes = boxes
        self.proc = AutoProcessor.from_pretrained(str(path))
        dtype = torch.float32 if device == "cpu" else torch.bfloat16
        self.model = AutoModelForImageTextToText.from_pretrained(str(path), dtype=dtype).to(device).eval()

    def read(self, image):
        import torch
        image = self.helper.prepare_image(image)
        prompt = self.helper.raw_prompt(self.helper.PROMPTS["text"])
        inputs = self.proc(text=[prompt], images=[image], return_tensors="pt").to(self.device)
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=4096, do_sample=False, repetition_penalty=1.0)
        ids = output[0, inputs["input_ids"].shape[1]:]
        if len(ids) == 4096 and int(ids[-1]) != self.proc.tokenizer.eos_token_id:
            raise ValueError("Page exceeded the OCR generation limit; split it into smaller images")
        text = self.proc.decode(ids, skip_special_tokens=True).strip()
        lines = []
        if self.boxes and text:
            with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
                image.save(tmp.name)
                lines = self.helper.attach_boxes(text, self.helper.mirage_lines(tmp.name))
        return text, lines


def evidence(tok, text):
    # The classifier sees both ends of a long page. The search index keeps it all.
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) <= 740:
        return text
    return tok.decode(ids[:510], clean_up_tokenization_spaces=False) + "\n…\n" + tok.decode(ids[-226:], clean_up_tokenization_spaces=False)


class Decision:
    def __init__(self, checkpoint, device, base_path=None):
        from kev.checkpoint import Checkpoint
        ck = Checkpoint(str(checkpoint))
        if base_path is not None:
            ck.meta.base = str(base_path)
            ck.meta.base_revision = None
        self.tok, self.model = ck.load(device)

    def predict(self, text):
        from kev.api import SystemOneRequest, to_record
        rec, meta = to_record(SystemOneRequest.model_validate(choice(evidence(self.tok, text))))
        enc = self.model.encode(self.tok, rec, max_state=1024, max_branch=2048, strict=True)
        return dict(zip(meta[0]["keys"], self.model.probs(enc)[0].tolist()))


def render(path):
    from PIL import Image, ImageOps, ImageSequence
    if path.suffix.lower() == ".pdf":
        if shutil.which("pdftoppm"):
            # Poppler pads numerical page names, so sorting by page number also handles 10+ pages.
            with tempfile.TemporaryDirectory() as tmp:
                prefix = Path(tmp)/"page"
                subprocess.run(["pdftoppm", "-scale-to", "1800", "-png",
                                str(path), str(prefix)], check=True)
                for file in sorted(prefix.parent.glob("page-*.png"), key=lambda f:int(f.stem.split("-")[-1])):
                    with Image.open(file) as frame:
                        yield frame.convert("RGB")
            return
        import pypdfium2 as pdfium
        with pdfium.PdfDocument(str(path)) as doc:
            for n in range(len(doc)):
                page = doc[n]
                try:
                    scale = min(2.5, 2048 / max(page.get_size()))
                    bitmap = page.render(scale=scale)
                    try:
                        yield bitmap.to_pil().convert("RGB")
                    finally:
                        bitmap.close()
                finally:
                    page.close()
    else:
        with Image.open(path) as image:
            for frame in ImageSequence.Iterator(image):
                yield ImageOps.exif_transpose(frame).convert("RGB")


def connect(path):
    db = sqlite3.connect(path, timeout=30)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS docs(path TEXT PRIMARY KEY, digest TEXT, fingerprint TEXT, kind TEXT, stamp TEXT);
        CREATE TABLE IF NOT EXISTS pages(path TEXT, page INTEGER, kind TEXT, boxes TEXT, PRIMARY KEY(path,page));
        CREATE VIRTUAL TABLE IF NOT EXISTS search USING fts5(path, page UNINDEXED, kind, body, tokenize='unicode61 remove_diacritics 2');
    """)
    return db


def erase(db, path):
    for table in ("docs", "pages", "search"):
        db.execute(f"DELETE FROM {table} WHERE path=?", (path,))


def stamp(path):
    s = path.stat()
    return f"{s.st_size}:{s.st_mtime_ns}:{s.st_ctime_ns}"


def index_file(db, path, version, get_models):
    start = stamp(path)
    name = str(path)
    old = db.execute("SELECT digest,stamp FROM docs WHERE path=? AND fingerprint=?", (name, version)).fetchone()
    if old and old[1] == start:
        return
    checksum = digest(path)
    if old and old[0] == checksum:
        with db:
            db.execute("UPDATE docs SET stamp=? WHERE path=?", (start, name))
        return
    ocr, decision = get_models()
    pages, votes = [], dict.fromkeys(LABELS, 0.0)
    for n, image in enumerate(render(path), 1):
        try:
            text, boxes = ocr.read(image)
        finally:
            image.close()
        probs = decision.predict(text) if text.strip() else {}
        for label, p in probs.items():
            votes[label] += p
        kind = max(probs, key=probs.get) if probs else "unclassified"
        pages.append((n, text, kind, boxes))
    if not pages or start != stamp(path) or digest(path) != checksum:
        raise ValueError("Empty file or file changed during indexing")
    kind = max(votes, key=votes.get) if any(votes.values()) else "unclassified"
    with db:
        erase(db, name)
        db.execute("INSERT INTO docs VALUES(?,?,?,?,?)", (name, checksum, version, kind, start))
        db.executemany("INSERT INTO pages VALUES(?,?,?,?)", [(name,n,k,json.dumps(b)) for n,t,k,b in pages])
        db.executemany("INSERT INTO search VALUES(?,?,?,?)", [(name,n,kind,t) for n,t,k,b in pages])
    print(f"{kind:22} {name} ({len(pages)} pages)", flush=True)


def scan(db, folder, version, get_models):
    failures = 0
    # Propagate traversal failures so an unreadable directory never looks like a deletion.
    def raise_error(error):
        raise error
    seen = set()
    for parent, dirs, names in os.walk(folder, onerror=raise_error):
        dirs[:] = [d for d in dirs if not d.startswith(".") and not (Path(parent)/d).is_symlink()]
        for name in sorted(names):
            p = Path(parent)/name
            if name.startswith(".") or p.is_symlink() or p.suffix.lower() not in FORMATS:
                continue
            seen.add(str(p))
            try:
                index_file(db, p, version, get_models)
            except Exception as exc:
                failures += 1
                print(f"{p}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    with db:
        for (old,) in db.execute("SELECT path FROM docs").fetchall():
            if Path(old).is_relative_to(folder) and old not in seen:
                erase(db, old)
    return failures


def search(db, query, kind):
    tokens = re.findall(r"[^\W_]+", query, flags=re.UNICODE)
    if not tokens and not kind:
        raise ValueError("Enter search words or a document type with --kind")
    if tokens:
        expression = " AND ".join('"' + word + '"*' for word in tokens)
        rows = db.execute("""SELECT path,page,kind,snippet(search,3,'[',']',' … ',18)
            FROM search WHERE search MATCH ? AND (?='' OR kind=?) ORDER BY bm25(search) LIMIT 100""",
            (expression, kind, kind))
    else:
        rows = db.execute("SELECT path,1,kind,'' FROM docs WHERE kind=? ORDER BY path LIMIT 100", (kind,))
    found = False
    for path, page, label, excerpt in rows:
        print(f"{path}  ·  page {page}  ·  {label}\n  {excerpt.strip()}")
        found = True
    if not found:
        print("No matching documents.")


def needs_uv(packages, script, args):
    cmd = ["uv", "run", "--no-project", "--python", "3.13"]
    for package in packages:
        cmd.extend(["--with", package])
    subprocess.run([*cmd, "python", str(script), *args], check=True)


def pack_trained(source, target, weights, report):
    changed = {"trained-checkpoint/" + k: v for k,v in weights.items()}
    meta = manifest()
    meta["training"] = report
    for name, data in changed.items():
        meta["files"][name] = hashlib.sha256(data).hexdigest()
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".ocr-kev-", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with zipfile.ZipFile(source) as src, zipfile.ZipFile(tmp_path, "w", allowZip64=True) as dst:
            for entry in src.infolist():
                if entry.filename == "manifest.json" or entry.filename.removeprefix("assets/") in changed:
                    continue
                with src.open(entry) as reader, dst.open(entry.filename, "w", force_zip64=True) as writer:
                    shutil.copyfileobj(reader, writer, 4 << 20)
            for name,data in changed.items():
                dst.writestr("assets/" + name, data)
            dst.writestr("manifest.json", json.dumps(meta, sort_keys=True))
        with zipfile.ZipFile(tmp_path) as z:
            if z.testzip() is not None:
                raise ValueError("Model archive verification failed")
        os.replace(tmp_path, target)
    finally:
        tmp_path.unlink(missing_ok=True)


def train(meta, target):
    if target.exists():
        with zipfile.ZipFile(target) as z:
            existing = json.loads(z.read("manifest.json"))
        if existing.get("training") and existing["recipe"] == meta["recipe"]:
            return
        if target != ARCHIVE and existing != meta:
            raise FileExistsError(f"A different model already exists at {target}")
    if meta.get("training"):
        if target != ARCHIVE:
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
                staged = Path(tmp.name)
            try:
                shutil.copyfile(ARCHIVE, staged)
                if digest(staged) != digest(ARCHIVE):
                    raise IOError("Copy verification failed")
                staged.replace(target)
            finally:
                staged.unlink(missing_ok=True)
        return
    assets = cache_assets(meta)
    with tempfile.TemporaryDirectory() as temp:
        result = Path(temp)/"candidate.zip"
        needs_uv(["modal==1.6.4"], assets/"cloud.py", [str(assets), str(result), meta["recipe"]])
        with zipfile.ZipFile(result) as z:
            weights = {name: z.read(name) for name in ("adapter_model.safetensors","head.pt","adapter_config.json","training_config.json")}
            report = json.loads(z.read("report.json"))
        pack_trained(ARCHIVE, target, weights, report)
        print(f"Trained model saved to {target}\n{json.dumps(report, indent=2)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", default="start", choices=["start","train","watch","index","search","info"])
    parser.add_argument("query", nargs="?", default="")
    parser.add_argument("--root", type=Path, default=DRIVE, help="Storage folder for the index, inbox and trained archive (default ~/OCR-KEV)")
    parser.add_argument("--inbox", type=Path, help="Folder of PDFs and images (default ROOT/OCR-Inbox)")
    parser.add_argument("--kind", choices=[*LABELS, "unclassified"], default="")
    parser.add_argument("--boxes", action="store_true", help="Also store Mirage line boxes (downloads detector once)")
    parser.add_argument("--runtime", action="store_true", help=argparse.SUPPRESS)
    a = parser.parse_args()
    meta = manifest()
    root = a.root.resolve()
    if a.command == "info":
        print(json.dumps({k:v for k,v in meta.items() if k != "files"}, indent=2))
        return
    if root == DRIVE:
        root.mkdir(exist_ok=True)
    if not root.is_dir():
        raise SystemExit(f"Storage volume unavailable: {root}")
    database = root/"OCR-KEV.sqlite3"
    if a.command == "search":
        if not database.exists():
            print("No documents have been indexed yet.")
        else:
            with contextlib.closing(connect(database)) as db:
                search(db, a.query, a.kind)
        return
    target = root/"OCR-KEV.pyz"
    if a.command in {"start", "train"}:
        # Keep two simultaneous launchers from submitting the same local training request.
        import fcntl
        with (root/".ocr-kev-training.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            train(meta, target)
        if a.command == "train":
            return
        args = ["watch", "--root", str(root)]
        if a.inbox:
            args.extend(["--inbox", str(a.inbox)])
        if a.boxes:
            args.append("--boxes")
        os.execv(sys.executable, [sys.executable, str(target), *args])
    if not a.runtime:
        deps = list(LOCAL_DEPS)
        if not shutil.which("pdftoppm"):
            deps.append("pypdfium2")
        if a.boxes:
            deps.extend(["cactus-compute==4.2.0", "rapidfuzz"])
        needs_uv(deps, ARCHIVE, [*sys.argv[1:], "--runtime"])
        return
    inbox = a.inbox.resolve() if a.inbox else root/"OCR-Inbox"
    if a.inbox and not inbox.is_dir():
        raise FileNotFoundError(inbox)
    inbox.mkdir(exist_ok=True)
    checkpoint = "trained-checkpoint" if (meta["training"] or {}).get("selected") == "candidate" else "checkpoint"
    version = hashlib.sha256((meta["recipe"] + meta["files"][checkpoint+"/head.pt"]
                             + meta["files"][checkpoint+"/adapter_model.safetensors"] + str(a.boxes)).encode()).hexdigest()
    models = []
    def load():
        if not models:
            import torch
            assets = cache_assets(meta)
            sys.path.insert(0, str(assets/"project"))
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
            # KEV's reference torch backend runs on CPU on macOS; OCR uses Metal when available.
            models.extend((OCR(assets/"ocr", device, a.boxes),
                           Decision(assets/checkpoint, "cuda" if device=="cuda" else "cpu", assets/"base")))
        return models
    print(f"{a.command.capitalize()} {inbox} → {database}", flush=True)
    with contextlib.closing(connect(database)) as db:
        while True:
            failures = scan(db, inbox, version, load)
            if a.command == "index":
                if failures:
                    raise SystemExit(1)
                return
            time.sleep(10)
