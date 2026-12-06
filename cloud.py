"""Private Modal training entry point, extracted from the model archive."""
import io
import json
import os
from pathlib import Path
import tempfile
import zipfile
import sys

import modal

DATASET = "nielsr/rvl_cdip_10_examples_per_class"


def transcribe_public(recipe):
    import hashlib
    from PIL import Image
    from huggingface_hub import HfApi, snapshot_download
    from pipeline import OCR, OCR_ID, OCR_REV, LABELS, read_rvl_pages

    directory = Path("/jobs")/recipe
    directory.mkdir(exist_ok=True)
    corpus = directory/"corpus.json"
    if corpus.is_file():
        return json.loads(corpus.read_text())
    # Freeze the conversion commit on first use, including across interrupted runs.
    revision_file = directory/"dataset-revision"
    if not revision_file.exists():
        rev = HfApi().dataset_info(DATASET, revision="refs/convert/parquet").sha
        revision_file.write_text(rev)
        volume.commit()
    rev = revision_file.read_text().strip()
    snapshot = Path(snapshot_download(DATASET, repo_type="dataset", revision=rev,
                                      allow_patterns=["*/train/*.parquet"]))
    pages = list(read_rvl_pages(snapshot))
    ocr = OCR(Path(snapshot_download(OCR_ID, revision=OCR_REV)), "cuda")
    docs = []
    for raw, label in pages:
        key = hashlib.sha256(raw).hexdigest()
        record_file = directory/(key + ".json")
        if record_file.exists():
            record = json.loads(record_file.read_text())
            if record["label"] != label:
                raise ValueError("Identical image has conflicting labels")
        else:
            with Image.open(io.BytesIO(raw)) as image:
                text, _ = ocr.read(image)
            record = {"label":label, "text":text, "id":key}
            record_file.write_text(json.dumps(record))
            if (len(docs)+1) % 10 == 0:
                volume.commit()
                print(f"OCR processed {len(docs)+1} pages", flush=True)
        docs.append(record)
    by_text = {}
    for doc in docs:
        text = " ".join(doc["text"].lower().split())
        if text and text not in by_text:
            by_text[text] = doc
    sets = {"train":[], "validation":[]}
    for label in LABELS:
        group = sorted((d for d in by_text.values() if d["label"] == label), key=lambda d:d["id"])
        if len(group) < 4:
            raise RuntimeError(f"Only {len(group)} usable OCR pages for {label}")
        sets["validation"].extend(group[:2])
        sets["train"].extend(group[2:])
    result = {"dataset":DATASET, "revision":rev, **sets}
    corpus.write_text(json.dumps(result))
    volume.commit()
    return result


def fit(recipe, corpus):
    import gc
    import subprocess
    import torch
    from kev.model import load_tokenizer
    from pipeline import BASE, BASE_REV, LABELS, Decision, choice, evidence
    directory = Path("/jobs")/recipe
    directory.mkdir(exist_ok=True)
    final = directory/"candidate.zip"
    if final.exists():
        return final.read_bytes()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        tok = load_tokenizer(BASE, BASE_REV)
        train = tmp/"train.jsonl"
        with train.open("w") as stream:
            for d in corpus["train"]:
                print(json.dumps(choice(evidence(tok, d["text"]), d["label"])), file=stream)
        ck = tmp/"candidate"
        subprocess.run([sys.executable, "-u", "-m", "kev.train", "--base", BASE,
                        "--base_revision", BASE_REV, "--init_from", "/root/parent",
                        "--data", str(train), "--out", str(ck), "--device","cuda","--dtype","bf16",
                        "--max_state","1024","--epochs","2","--lr","1e-5","--batch","2",
                        "--accum","2","--checkpointing","1","--seed","37","--p_none","0",
                        "--p_none_distract","0","--p_distract","0"], check=True, cwd="/root")
        results = {}
        for label, path in [("parent", "/root/parent"), ("candidate", ck)]:
            model = Decision(path, "cuda")
            correct = dict.fromkeys(LABELS, 0)
            for doc in corpus["validation"]:
                probs = model.predict(doc["text"])
                correct[doc["label"]] += int(max(probs, key=probs.get) == doc["label"])
            results[label] = sum(correct.values())/len(corpus["validation"])
            del model
            gc.collect()
            torch.cuda.empty_cache()
        # The saved archive records which checkpoint is active. Always persist the candidate on Modal.
        selected = "candidate" if results["candidate"] >= results["parent"] else "parent"
        report = {"dataset":corpus["dataset"], "dataset_revision":corpus["revision"],
                  "training_pages":len(corpus["train"]), "validation_pages":len(corpus["validation"]),
                  "validation_top1":results, "selected":selected, "epochs":2,
                  "train_ids":[r["id"] for r in corpus["train"]],
                  "validation_ids":[r["id"] for r in corpus["validation"]]}
        pieces = ("adapter_config.json","adapter_model.safetensors","head.pt","training_config.json")
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as tempzip:
            partial = Path(tempzip.name)
        with zipfile.ZipFile(partial, "w") as z:
            for name in pieces:
                z.write(ck/name, name)
            z.writestr("report.json", json.dumps(report))
        partial.replace(final)
        volume.commit()
    return final.read_bytes()


volume = modal.Volume.from_name("ocr-kev-document-types-v1", create_if_missing=True)
hf = modal.Volume.from_name("kev-hf-cache", create_if_missing=True)


def main():
    assets, output, recipe = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    app = modal.App("ocr-kev-document-types")
    ocr_img = (modal.Image.debian_slim(python_version="3.13")
               .uv_pip_install("torch==2.14.0","torchvision==0.29.0","transformers==5.17.0",
                               "pillow","pyarrow","huggingface_hub")
               .env({"HF_HOME":"/hf","PYTHONPATH":"/root"})
               .add_local_file(assets/"pipeline.py","/root/pipeline.py"))
    project = assets/"project"
    kev_img = (modal.Image.debian_slim(python_version="3.13").apt_install("git")
               .uv_sync(uv_project_dir=str(project), groups=[], extras=["serve"])
               .uv_pip_install("flash-linear-attention==0.5.2","fla-core==0.5.2","triton==3.7.1")
               .env({"HF_HOME":"/hf","PYTHONPATH":"/root","TOKENIZERS_PARALLELISM":"false"})
               .add_local_dir(project/"kev","/root/kev")
               .add_local_dir(assets/"checkpoint","/root/parent")
               .add_local_file(assets/"pipeline.py","/root/pipeline.py"))
    params = dict(gpu="H100", memory=32768, retries=0, max_containers=1,
                  volumes={"/jobs":volume,"/hf":hf}, serialized=True)
    ocr = app.function(image=ocr_img, timeout=5400, **params)(transcribe_public)
    train = app.function(image=kev_img, timeout=2700, **params)(fit)
    with modal.enable_output(), app.run():
        corpus = ocr.remote(recipe)
        output.write_bytes(train.remote(recipe, corpus))


if __name__ == "__main__":
    os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION","2026.10")
    main()
