#!/usr/bin/env python3
"""
Reproducible ScreenSpot-v2 Mobile (449 iOS & Android samples) evaluator for advnt-vision-9b.

Evaluates zero-OCR raw-screenshot GUI grounding over an OpenAI-compatible
/v1/chat/completions endpoint (e.g., llama-server) against `lmms-lab/ScreenSpot-v2`.

Reference result for advnt-vision-9b (Q4_K_M GGUF + BF16 mmproj on RTX 4080):
  - Total: 94.21% (423/449)
  - Text:  99.22% (256/258)
  - Icon:  87.43% (167/191)
  - p50:   702 ms | Parse errors: 0

Usage:
    pip install datasets pillow
    python eval/eval_screenspot_v2.py \
        --base-url http://127.0.0.1:8080/v1 \
        --model advnt-vision-9b \
        --out results_screenspot_v2.json
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import re
import time
import urllib.request
from pathlib import Path
from typing import Optional

from datasets import load_dataset
from PIL import Image

SYSTEM_PROMPT = "\n".join(
    [
        "You control a phone screen directly from raw screenshots (no OCR boxes).",
        "Coordinates are normalized 0..1000 integers [x, y] with [0, 0] at top-left and [1000, 1000] at bottom-right.",
        'Return ONLY valid JSON: {"thought": "<=25 words: active UI layer, iOS/Android pattern, exact target", "action": "...", "point": [x, y] or null, "field": "..." or null}.',
        "Valid actions: tap, double_tap, long_press, type, clear_field, swipe_up, swipe_down, swipe_left, swipe_right, home, wait, handoff, done, give_up.",
        "- For tap/double_tap/long_press/clear_field(on a specific field), provide exact [x, y] center of the target control.",
        '- For type when named fields are listed, set "field" to the exact field key and "point" to null.',
        "- Always check the top-most UI layer first (ignore dimmed controls behind modals or bottom sheets).",
        "- In way-out/rescue mode (dismiss blocking popup/sheet/sub-page): NEVER tap forward buttons (Next/Post/Publish/Continue/Allow). Swipe down bottom sheets (look for top grab handle or overlay card), swipe left left-side drawers, swipe right App Library, press home ONLY on wrong apps (Safari/App Store/Spotlight, NOT iOS Home Screen), wait on clean feeds, Home Screen, or loading screens.",
    ]
)


def encode_image(im: Image.Image, max_side: int = 1152, max_pixels: int = 1048576) -> str:
    im = im.convert("RGB")
    w, h = im.size
    if w * h > max_pixels:
        s = math.sqrt(max_pixels / (w * h))
        im = im.resize((max(32, int(w * s)), max(32, int(h * s))), Image.BICUBIC)
    elif max(w, h) > max_side:
        s = max_side / max(w, h)
        im = im.resize((max(32, int(w * s)), max(32, int(h * s))), Image.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def call_vlm(
    base_url: str,
    model: str,
    b64: str,
    instruction: str,
    max_tokens: int = 110,
) -> tuple[str, float]:
    body = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Find and tap: {instruction}"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                    },
                ],
            },
        ],
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    ms = (time.perf_counter() - t0) * 1000.0
    return data["choices"][0]["message"]["content"], ms


def parse_point(raw: str) -> tuple[Optional[dict], Optional[tuple[float, float]]]:
    txt = re.sub(r"<think>.*?</think>", "", raw.strip(), flags=re.S).strip()
    txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt).strip()
    m = re.search(r"\{.*\}", txt, flags=re.S)
    if not m:
        return None, None
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None, None
    if not isinstance(obj, dict):
        return None, None
    pt = obj.get("point")
    if isinstance(pt, dict) and "x" in pt and "y" in pt:
        x, y = float(pt["x"]), float(pt["y"])
    elif isinstance(pt, (list, tuple)) and len(pt) == 2:
        try:
            x, y = float(pt[0]), float(pt[1])
        except Exception:
            return obj, None
    else:
        return obj, None
    if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
        x, y = x * 1000.0, y * 1000.0
    return obj, (max(0.0, min(1000.0, x)), max(0.0, min(1000.0, y)))


def percentile(values: list[float], p: float) -> int:
    if not values:
        return 0
    s = sorted(values)
    return int(round(s[min(len(s) - 1, int(len(s) * p / 100.0))]))


def evaluate(
    base_url: str,
    model: str,
    max_side: int = 1152,
    max_pixels: int = 1048576,
    limit: Optional[int] = None,
) -> dict:
    ds = load_dataset("lmms-lab/ScreenSpot-v2", split="train")
    rows = [
        r for r in ds if str(r.get("data_source", "")).lower() in ("ios", "android")
    ]
    if limit is not None:
        rows = rows[:limit]

    print(
        f"Evaluating {model} on ScreenSpot-v2 Mobile ({len(rows)} samples, max_side={max_side})...",
        flush=True,
    )
    stats = {
        "text_ok": 0,
        "text_n": 0,
        "icon_ok": 0,
        "icon_n": 0,
        "ios_ok": 0,
        "ios_n": 0,
        "android_ok": 0,
        "android_n": 0,
        "parse_err": 0,
    }
    lat_ms: list[float] = []
    misses: list[dict] = []

    for i, r in enumerate(rows):
        im: Image.Image = r["image"]
        w, h = im.size
        bx, by, bw, bh = r["bbox"]
        x1, y1, x2, y2 = bx, by, bx + bw, by + bh

        raw, ms = call_vlm(
            base_url,
            model,
            encode_image(im, max_side=max_side, max_pixels=max_pixels),
            r["instruction"],
        )
        lat_ms.append(ms)
        parsed, pt = parse_point(raw)
        if not parsed or not pt:
            stats["parse_err"] += 1
            hit = False
        else:
            px, py = (pt[0] / 1000.0) * w, (pt[1] / 1000.0) * h
            hit = (x1 <= px <= x2) and (y1 <= py <= y2)

        if not hit:
            misses.append(
                {
                    "idx": i,
                    "source": r["data_source"],
                    "type": r["data_type"],
                    "instruction": r["instruction"],
                    "bbox_1000": [
                        round(x1 / w * 1000),
                        round(y1 / h * 1000),
                        round(x2 / w * 1000),
                        round(y2 / h * 1000),
                    ],
                    "pred_1000": [round(pt[0]), round(pt[1])] if pt else None,
                    "thought": str(parsed.get("thought", ""))[:100]
                    if parsed
                    else raw[:100],
                }
            )

        if r["data_type"] == "icon":
            stats["icon_n"] += 1
            stats["icon_ok"] += int(hit)
        else:
            stats["text_n"] += 1
            stats["text_ok"] += int(hit)

        src = str(r["data_source"]).lower()
        if src == "ios":
            stats["ios_n"] += 1
            stats["ios_ok"] += int(hit)
        else:
            stats["android_n"] += 1
            stats["android_ok"] += int(hit)

        if (i + 1) % 50 == 0 or (i + 1) == len(rows):
            tok = stats["text_ok"] + stats["icon_ok"]
            tn = stats["text_n"] + stats["icon_n"]
            print(
                f"  [{tn}/{len(rows)}] total={tok}/{tn} ({100*tok/tn:.2f}%) | "
                f"text={stats['text_ok']}/{stats['text_n']} ({100*stats['text_ok']/max(stats['text_n'],1):.2f}%) | "
                f"icon={stats['icon_ok']}/{stats['icon_n']} ({100*stats['icon_ok']/max(stats['icon_n'],1):.2f}%) | "
                f"p50={percentile(lat_ms, 50)}ms",
                flush=True,
            )

    tok = stats["text_ok"] + stats["icon_ok"]
    tn = stats["text_n"] + stats["icon_n"]
    return {
        "model": model,
        "max_side": max_side,
        "max_pixels": max_pixels,
        "total": f"{tok}/{tn}",
        "pct": round(100.0 * tok / max(tn, 1), 2),
        "text": f"{stats['text_ok']}/{stats['text_n']}",
        "text_pct": round(100.0 * stats["text_ok"] / max(stats["text_n"], 1), 2),
        "icon": f"{stats['icon_ok']}/{stats['icon_n']}",
        "icon_pct": round(100.0 * stats["icon_ok"] / max(stats["icon_n"], 1), 2),
        "ios": f"{stats['ios_ok']}/{stats['ios_n']}",
        "ios_pct": round(100.0 * stats["ios_ok"] / max(stats["ios_n"], 1), 2),
        "android": f"{stats['android_ok']}/{stats['android_n']}",
        "android_pct": round(
            100.0 * stats["android_ok"] / max(stats["android_n"], 1), 2
        ),
        "p50_ms": percentile(lat_ms, 50),
        "p90_ms": percentile(lat_ms, 90),
        "parse_err": stats["parse_err"],
        "misses": misses,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate advnt-vision-9b on ScreenSpot-v2 Mobile (zero OCR)."
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="advnt-vision-9b")
    parser.add_argument("--max-side", type=int, default=1152)
    parser.add_argument("--max-pixels", type=int, default=1048576)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default=None, help="Optional JSON output file path")
    args = parser.parse_args()

    res = evaluate(
        base_url=args.base_url,
        model=args.model,
        max_side=args.max_side,
        max_pixels=args.max_pixels,
        limit=args.limit,
    )
    summary = {k: v for k, v in res.items() if k != "misses"}
    print("\n=== ScreenSpot-v2 Mobile Summary ===")
    print(json.dumps(summary, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2))
        print(f"Saved full results (including misses) to {args.out}")


if __name__ == "__main__":
    main()
