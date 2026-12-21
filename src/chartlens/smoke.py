"""Model smoke test: memory, image input and answer format.

    python -m chartlens.smoke                       # synthetic bar chart with known answer
    python -m chartlens.smoke --image chart.png --question "..."
"""

from __future__ import annotations

import argparse
import time

from PIL import Image, ImageDraw

from chartlens import prompts
from chartlens.config import load_config
from chartlens.model.parsing import parse_number
from chartlens.runner import gpu_memory

VALUES = {"A": 12, "B": 30, "C": 21, "D": 7}


def synthetic_chart() -> Image.Image:
    """Single-series vertical bar chart with printed values."""
    img = Image.new("RGB", (480, 360), "white")
    d = ImageDraw.Draw(img)
    d.line([(40, 320), (460, 320)], fill="black")
    for i, (label, v) in enumerate(VALUES.items()):
        x0, top = 70 + i * 100, 320 - v * 9
        d.rectangle([x0, top, x0 + 50, 320], fill=(66, 114, 196))
        d.text((x0 + 18, top - 14), str(v), fill="black")
        d.text((x0 + 20, 328), label, fill="black")
    return img


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--image")
    p.add_argument("--question", default="What is the value of C?")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = p.parse_args(argv)

    from chartlens.model import load_model

    cfg = load_config(args.config, args.set)
    model = load_model(cfg)
    print("after load:", getattr(model, "info", None) or gpu_memory())

    image = Image.open(args.image).convert("RGB") if args.image else synthetic_chart()
    start = time.perf_counter()
    raw = model.ask(image, prompts.DIRECT_ANSWER.format(question=args.question))
    print(f"latency: {time.perf_counter() - start:.2f}s")
    print("raw output:", repr(raw))
    print("parsed:", parse_number(raw))
    if not args.image:
        print("expected:", VALUES["C"])
    print(f"model time: {model.total_model_time_s:.2f}s")
    print("after generate:", gpu_memory())


if __name__ == "__main__":
    main()
