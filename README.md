<p align="center">
  <img src="assets/hero-banner.png" alt="advnt-vision-9b — Zero-OCR Mobile Vision" width="100%" />
</p>

<p align="center">
  <a href="https://huggingface.co/arthuryeti/advnt-vision-9b"><img src="https://img.shields.io/badge/Hugging%20Face-advnt--vision--9b-ffd21e?style=for-the-badge&logo=huggingface&logoColor=000" alt="Hugging Face Model" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-7cc4fa?style=for-the-badge" alt="Apache 2.0 License" /></a>
  <img src="https://img.shields.io/badge/ScreenSpot--v2%20Mobile-94.21%25-4ca4f6?style=for-the-badge" alt="ScreenSpot-v2 Mobile 94.21%" />
  <img src="https://img.shields.io/badge/RTX%204080%20p50-702%20ms%20%7C%206.6%20GiB-111827?style=for-the-badge" alt="702ms p50 on RTX 4080" />
</p>

# advnt-vision-9b

**Open-weights, zero-OCR mobile find-and-act model (`Qwen3.5-9B` fine-tune) that runs locally in 6.6 GiB VRAM.**

`advnt-vision-9b` is not just a button-finder — give it a goal and a **raw iOS or Android screenshot**, and it decides what action to take next (`tap`, `double_tap`, `long_press`, `type`, `clear_field`, `swipe_*`, `home`, `wait`, `done`) and outputs exact normalized `[x, y]` tap coordinates in **~700 ms** on a single consumer GPU — with **no OCR step**, **no drawn bounding boxes**, and **no accessibility tree**.

### Highlights

- **94.21% (`423/449`) on ScreenSpot-v2 Mobile** — evaluated strictly zero-OCR on unseen iOS & Android apps
  - **99.22% (`256/258`)** Text Grounding (**100%** Android text, **98.5%** iOS text)
  - **87.43% (`167/191`)** Unlabeled Icon Grounding (**+14.6 pts** over stock `Qwen3.5-4B`)
- **6.6 GiB VRAM & 702 ms p50** on an NVIDIA RTX 4080 using `Q4_K_M` GGUF (`5.3 GB`) + `BF16` mmproj (`880 MB`)
- **0 JSON parse errors** across all 566 evaluation runs
- **Apache 2.0** weights on [Hugging Face (`arthuryeti/advnt-vision-9b`)](https://huggingface.co/arthuryeti/advnt-vision-9b)

---

## Benchmarks

All models were benchmarked locally on the same RTX 4080 `llama-server` harness (`--image-min-tokens 1024`, `max_side=1152`, `max_pixels=1048576`, `temperature=0.0`, `enable_thinking=False`, zero OCR):

| Model | ScreenSpot-v2 Mobile (449) | Text (258) | Unlabeled Icons (191) | Latency (p50) | VRAM | Internal iOS UX | Parse Errs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`advnt-vision-9b` (`Q4_K_M`)** | **94.21%** (`423/449`) | **99.22%** | **87.43%** | `702 ms` | `6.6 GiB` | **94.02%** (`110/117`) | **0** |
| `qwen3.5-9b-ocrfree-v1` (`Q4_K_M`) | 93.54% (`420/449`) | 98.84% | 86.39% | `635 ms` | `6.7 GiB` | 92.31% (`108/117`) | 0 |
| `qwen3.5-4b-ocrfree-v1` (`Q4_K_M`) | 91.98% (`413/449`) | 97.67% | 84.29% | `426 ms` | `4.2 GiB` | 94.59% (`105/111`) | 0 |
| `qwen3.5-9b-ocr-v4` *(OCR-trained, run raw)* | 89.09% (`400/449`) | 96.90% | 78.53% | `726 ms` | `6.7 GiB` | 67.57% (`75/111`) | 8 |
| `Qwen3.5-4B` *(stock zero-shot)* | 82.63% (`371/449`) | 89.92% | 72.77% | — | — | — | — |

<details>
<summary>View Benchmark Launch Card (4:5 Visual Summary)</summary>
<p align="center">
  <img src="assets/twitter-launch-poster.png" alt="advnt-vision-9b Benchmark Poster" width="600" />
</p>
</details>

---

## Quickstart

### 1. Run `llama-server`

Requires a recent build of [`llama.cpp`](https://github.com/ggml-org/llama.cpp) with Qwen3.5 multimodal support (`>= b5200`).

**Option A — One-line launch directly from Hugging Face:**

```bash
llama-server \
  -hf arthuryeti/advnt-vision-9b:Q4_K_M \
  --mmproj-url https://huggingface.co/arthuryeti/advnt-vision-9b/resolve/main/mmproj-advnt-vision-9b-BF16.gguf \
  --alias advnt-vision-9b \
  --host 127.0.0.1 --port 8080 \
  --image-min-tokens 1024 \
  --ctx-size 16384 \
  --n-gpu-layers 999 \
  --flash-attn on \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --batch-size 1024 --ubatch-size 512
```

**Option B — Use the included router preset ([`configs/llama-router-preset.ini`](configs/llama-router-preset.ini)):**

```bash
llama-server \
  --host 127.0.0.1 --port 8080 \
  --models-preset configs/llama-router-preset.ini \
  --models-max 1 --models-autoload
```

> **Important:** Always keep `--image-min-tokens 1024`. Lowering the vision token budget blurs small mobile icons (close buttons, switches, top-bar actions) and hurts grounding accuracy.

### 2. Ground any raw phone screenshot

```bash
pip install pillow
python examples/infer.py \
  --image /path/to/screenshot.png \
  --prompt "Find and tap: Settings gear icon" \
  --out predicted.png
```

Example JSON output:

```json
{
  "latency_ms": 684.2,
  "image_size": [1170, 2532],
  "thought": "Settings gear icon at top-right of the profile header",
  "action": "tap",
  "point": [928.0, 84.0],
  "field": null,
  "pixel_point": [1086, 213],
  "annotated_image": "predicted.png"
}
```

### 3. Reproduce ScreenSpot-v2 Mobile (`94.21%`)

```bash
pip install datasets pillow
python eval/eval_screenspot_v2.py \
  --base-url http://127.0.0.1:8080/v1 \
  --model advnt-vision-9b \
  --out screenspot_v2_results.json
```

---

## Training Recipe

Why did a 9B Q4 model reach **94.21%** zero-OCR? Three lessons mattered most:

1. **Train directly on raw pixels — drop OCR completely:**
   Earlier models trained with OCR bounding-box overlays learned to rely on numbered box tags and collapsed (`67.6%`) whenever OCR missed an icon or modal button. Training both the **vision encoder and language backbone** jointly on raw screenshots forced genuine spatial grounding.
2. **Audit box geometry ruthlessly:**
   Full-row Android accessibility containers (`[0..1000]` wide boxes centered at `x=500`) silently poison right-aligned switches and icons. Filtering training data strictly to tight, real UI control bounds fixed toggle and icon accuracy immediately.
3. **SFT → Verifiable GRPO → `0.5×` LoRA Blend:**
   - **Stage 1 (`v1`):** Broad real-world OCR-free SFT (~13.2k examples) + 300 steps of verifiable-reward GRPO (hit-in-box + center-distance + strict JSON format reward).
   - **Stage 2 (`v3`):** Surgical real-world hard-case LoRA (`r=32`) targeting small unlabeled icons, right-side switches, and tricky modal dismissal patterns + 150 steps of GRPO.
   - **Stage 3 (`advnt-vision-9b`):** Blending `v3` at `0.5×` onto `v1` across both vision and language adapters outperformed both checkpoints individually (`93.54%` → `94.21%` ScreenSpot-v2, `92.31%` → `94.02%` real iOS UX).

---

## Repository Structure

```text
advnt-vision-9b/
├── assets/
│   ├── hero-banner.png              # 1600×900 hero banner
│   └── twitter-launch-poster.png    # 1200×1500 benchmark launch card
├── configs/
│   └── llama-router-preset.ini      # Ready-to-run llama-server preset
├── eval/
│   └── eval_screenspot_v2.py        # Reproducible ScreenSpot-v2 Mobile evaluator
├── examples/
│   └── infer.py                     # Minimal raw-screenshot CLI + tap crosshair visualizer
├── LICENSE                          # Apache 2.0
└── README.md
```

---

## Related Release

- **[`arthuryeti/advnt-screen-parser`](https://huggingface.co/arthuryeti/advnt-screen-parser)** — compact mobile screen parser companion model.

## License

Apache 2.0 — see [`LICENSE`](LICENSE). Base model: [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B).
