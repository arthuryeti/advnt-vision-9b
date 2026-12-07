#!/usr/bin/env python3
"""
Minimal zero-OCR mobile GUI grounding client for advnt-vision-9b.

Sends a raw phone screenshot and a natural-language instruction to a local
OpenAI-compatible llama-server endpoint, prints the parsed JSON action + [x, y]
coordinates (normalized 0..1000 and pixel space), and optionally saves an
annotated screenshot showing the predicted tap target.

Usage:
    python examples/infer.py \
        --image screenshot.png \
        --prompt "Find and tap: Settings gear icon" \
        --out predicted.png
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
from typing import Any

from PIL import Image, ImageDraw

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


def encode_screenshot(
    image: Image.Image,
    max_side: int = 1152,
    max_pixels: int = 1048576,
    jpeg_quality: int = 90,
) -> str:
    """Resize a screenshot while preserving aspect ratio and encode as base64 JPEG."""
    im = image.convert("RGB")
    w, h = im.size
    if w * h > max_pixels:
        scale = math.sqrt(max_pixels / (w * h))
        im = im.resize(
            (max(32, int(w * scale)), max(32, int(h * scale))), Image.BICUBIC
        )
    elif max(w, h) > max_side:
        scale = max_side / max(w, h)
        im = im.resize(
            (max(32, int(w * scale)), max(32, int(h * scale))), Image.BICUBIC
        )
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=jpeg_quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def parse_action(raw: str) -> dict[str, Any]:
    """Extract and normalize the JSON response from the model."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw.strip(), flags=re.S).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned).strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.S)
    if not match:
        raise ValueError(f"Could not locate JSON object in response: {raw!r}")
    obj = json.loads(match.group(0))
    pt = obj.get("point")
    if isinstance(pt, dict) and "x" in pt and "y" in pt:
        pt = [float(pt["x"]), float(pt["y"])]
    elif isinstance(pt, (list, tuple)) and len(pt) == 2:
        pt = [float(pt[0]), float(pt[1])]
    else:
        pt = None

    if pt is not None:
        x, y = pt
        if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
            x, y = x * 1000.0, y * 1000.0
        obj["point"] = [
            round(max(0.0, min(1000.0, x)), 1),
            round(max(0.0, min(1000.0, y)), 1),
        ]
    else:
        obj["point"] = None
    return obj


def ground_screenshot(
    base_url: str,
    model: str,
    image: Image.Image,
    prompt: str,
    max_side: int = 1152,
    max_pixels: int = 1048576,
    max_tokens: int = 120,
) -> tuple[dict[str, Any], float, str]:
    b64 = encode_screenshot(image, max_side=max_side, max_pixels=max_pixels)
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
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
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    raw = data["choices"][0]["message"]["content"]
    return parse_action(raw), elapsed_ms, raw


def draw_target(image: Image.Image, pt_1000: list[float], out_path: Path) -> None:
    canvas = image.convert("RGB").copy()
    w, h = canvas.size
    px = (pt_1000[0] / 1000.0) * w
    py = (pt_1000[1] / 1000.0) * h
    r = max(12, int(min(w, h) * 0.032))
    draw = ImageDraw.Draw(canvas)
    draw.ellipse((px - r, py - r, px + r, py + r), outline=(124, 196, 250), width=4)
    draw.ellipse((px - 5, py - 5, px + 5, py + 5), fill=(124, 196, 250))
    draw.line((px - r * 1.4, py, px + r * 1.4, py), fill=(124, 196, 250), width=2)
    draw.line((px, py - r * 1.4, px, py + r * 1.4), fill=(124, 196, 250), width=2)
    canvas.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run advnt-vision-9b on a raw mobile screenshot via llama-server."
    )
    parser.add_argument("--image", required=True, help="Path to mobile screenshot PNG/JPG")
    parser.add_argument(
        "--prompt",
        required=True,
        help='Instruction, e.g. "Find and tap: Settings gear icon"',
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8080/v1",
        help="OpenAI-compatible llama-server base URL (default: http://127.0.0.1:8080/v1)",
    )
    parser.add_argument(
        "--model",
        default="advnt-vision-9b",
        help="Model alias served by llama-server (default: advnt-vision-9b)",
    )
    parser.add_argument("--max-side", type=int, default=1152)
    parser.add_argument("--max-pixels", type=int, default=1048576)
    parser.add_argument(
        "--out",
        default=None,
        help="Optional output image path to render the predicted tap crosshair",
    )
    args = parser.parse_args()

    image = Image.open(args.image)
    w, h = image.size
    result, latency_ms, _ = ground_screenshot(
        base_url=args.base_url,
        model=args.model,
        image=image,
        prompt=args.prompt,
        max_side=args.max_side,
        max_pixels=args.max_pixels,
    )

    output = {
        "latency_ms": round(latency_ms, 1),
        "image_size": [w, h],
        **result,
    }
    if result.get("point"):
        x1000, y1000 = result["point"]
        output["pixel_point"] = [round(x1000 / 1000.0 * w), round(y1000 / 1000.0 * h)]
        if args.out:
            draw_target(image, result["point"], Path(args.out))
            output["annotated_image"] = str(args.out)

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
