> **Moved.** Brolly now lives inside Trove as its footage search engine:
> https://github.com/limmxc1/trove (folder `engine/`). This repository is kept
> as history and receives no further changes.

# Brolly

Find the right b-roll in seconds, on your own Mac. Describe a scene, type words that appear on screen or that someone said, or point it at a person, and Brolly returns the exact clips and the moments they happen. Everything runs on-device: no uploads, no accounts, no cloud, no monthly cost.

> Brolly is built on [sentrysearch](https://github.com/ssrajadh/sentrysearch) and adds a browser UI plus on-screen-text, spoken-word, and face search. See [Built on](#built-on) for full credits.

![Brolly](broll-landing.png)

## What it does

- **Scene search**: describe the shot in plain language ("someone handing over a box", "boats on the river at night").
- **On-screen text**: find a booth name, a slide title, or a product label that appears in the picture.
- **Spoken words**: find a phrase someone said on camera.
- **People**: enroll someone from a few reference photos, then find every clip they appear in, pointed at the moments they are on screen.

Plus reference-image search, folder and metadata filters (length, date, resolution), duplicate-take grouping, favorites and collections, and one-click export to a folder you can drop straight into CapCut. Footage is indexed once and searched instantly, and nothing ever leaves your machine.

## Quick start

Requires an Apple Silicon Mac (M1 or newer) with 24GB of memory or more, and Homebrew.

```bash
git clone https://github.com/ImNuza/brolly.git
cd brolly
./brolly.sh setup                    # installs uv, Python 3.12, ffmpeg, and deps
cp brolly.conf.example brolly.conf   # then set BROLL_FOOTAGE to your footage folder
./brolly.sh index                    # indexes footage; first run downloads the models
./brolly.sh start                    # opens the search UI at http://localhost:8756
```

The full walkthrough, including the People feature, model choices for higher-RAM Macs, and troubleshooting, is in [HOWTO.md](HOWTO.md).

## Built on

Brolly stands on excellent open-source work:

- **[sentrysearch](https://github.com/ssrajadh/sentrysearch)** by ssrajadh: the semantic scene-search engine Brolly is forked from (local Qwen3-VL embedding plus a ChromaDB vector store). Brolly is the b-roll-focused web app layered on top, with face, on-screen-text, and spoken-word search added.
- **[Qwen3-VL-Embedding](https://github.com/QwenLM)** (Alibaba Qwen team): the local model that embeds video scenes for text and image search.
- **[ChromaDB](https://github.com/chroma-core/chroma)**: the local vector store.
- **[InsightFace](https://github.com/deepinsight/insightface)**: face detection and recognition (the buffalo_l pack) for the People feature, run with **[ONNX Runtime](https://github.com/microsoft/onnxruntime)**.
- **[whisper.cpp](https://github.com/ggerganov/whisper.cpp)** via **[pywhispercpp](https://pypi.org/project/pywhispercpp/)**: on-device speech transcription.
- **[ocrmac](https://pypi.org/project/ocrmac/)**: on-screen-text recognition through Apple's Vision framework.
- **[FastAPI](https://github.com/fastapi/fastapi)** and **[ffmpeg](https://ffmpeg.org/)**: the local web backend and media processing.

## License

Brolly's own code follows the license in [LICENSE](LICENSE). One thing to know: the InsightFace **buffalo_l** pretrained face models are licensed for **non-commercial research use only**. That is fine for personal and internal use on your own footage, but the face models would need to be replaced or relicensed before Brolly could be used in a commercial product.
