<div align="center">

# OCR-KEV

Local OCR, document types and full-text search for a folder of scans.

[![CI](https://github.com/Gitguy268/ocr-kev/actions/workflows/ci.yml/badge.svg)](https://github.com/Gitguy268/ocr-kev/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/weights-Hugging%20Face-yellow)](https://huggingface.co/Lucasgitguy-co/OCR-KEV)

</div>

OCR-KEV reads the PDFs and images you drop into a folder, sorts each document into one of 16 types and keeps a local full-text search index. Everything runs on your own machine. [Xiaomi-OCR-0-Mirage](https://huggingface.co/Lucasgitguy-co/Xiaomi-OCR-0-Mirage) transcribes each page. A [Kev-0.8B](https://huggingface.co/jaredpalmer/kev-0.8b) decision model, fine-tuned for document types, picks the type from the text. The index is SQLite FTS5.

The types are letter, form, email, handwritten, advertisement, scientific report, scientific publication, specification, file folder, news article, budget, invoice, presentation, questionnaire, resume and memo.

## Build and run

You need Python 3.13 or newer (older versions can't import a zip archive over 2 GB), [uv](https://docs.astral.sh/uv/) and about 8 GB of free disk. `build.py` downloads the models from Hugging Face and the Kev source from GitHub, checks every file against the SHA-256 list in `manifest.json` and writes one self-contained archive.

```sh
python3 -m pip install huggingface_hub
python3 build.py OCR-KEV.pyz
python3 OCR-KEV.pyz            # index ~/OCR-KEV/OCR-Inbox and keep watching it
python3 OCR-KEV.pyz search "invoice total" --kind invoice
python3 OCR-KEV.pyz info       # model revisions and training report
```

On first run, uv installs the pinned runtime (PyTorch, transformers, peft) and the archive unpacks its models to `~/Library/Caches/ocr-kev`. Use `--root DIR` to keep the index and inbox somewhere else, `--inbox DIR` to watch another folder, and `--boxes` to also store line boxes. Boxes use the cactus-compute package with its usage counts turned off (`CACTUS_TELEMETRY=0`). PDF pages render with `pdftoppm` if it is installed and with pypdfium2 otherwise. OCR uses Metal or CUDA when available. Kev runs on the CPU on macOS.

## Training

The document-type head was fine-tuned on Modal (`cloud.py`) from Kev-0.8B for 2 epochs. The training data was 128 pages from the public [RVL-CDIP sample](https://huggingface.co/datasets/nielsr/rvl_cdip_10_examples_per_class) (revision `cc19162`), transcribed by the same OCR model. On 32 held-out pages, top-1 accuracy rose from 25.0% for the original Kev to 43.8% for the fine-tune. The fine-tune is the selected checkpoint. 32 pages is a small check, so treat the number as a rough guide. The weights are on [Hugging Face](https://huggingface.co/Lucasgitguy-co/OCR-KEV).

## Licence

The code is MIT. The models keep their own licences. See [NOTICE](NOTICE).
