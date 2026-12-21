"""Qwen2.5-VL-3B-Instruct inference, shared by all pipelines.

    model = load_model(cfg)        # QwenVL, or RemoteQwenVL when cfg["backend"] == "remote"
    model.ask(image, "What is ...?")                      # one image + one prompt
    model.chat([{"role": "user", "content": [             # multi-turn / multi-image
        {"type": "image", "image": pil_or_path},
        {"type": "text", "text": "..."}]}])

Decoding is always greedy so all configurations are deterministic and comparable.
"""

from __future__ import annotations

import time
from pathlib import Path

from PIL import Image


class ChatModel:
    """Interface shared by the local QwenVL and RemoteQwenVL.

    Subclasses implement `chat` and keep `num_calls` and `total_model_time_s`
    (generation time only, no queueing or network) up to date.
    """

    num_calls: int = 0
    total_model_time_s: float = 0.0

    def chat(self, messages: list[dict], max_new_tokens: int | None = None) -> str:
        raise NotImplementedError

    def ask(self, image: Image.Image | str | Path, prompt: str, **kwargs) -> str:
        return self.chat([{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ]}], **kwargs)


class QwenVL(ChatModel):
    def __init__(
        self,
        name: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        revision: str = "main",
        dtype: str = "float16",
        attn_implementation: str = "sdpa",
        device_map: str = "auto",
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        max_new_tokens: int = 64,
    ):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            name, revision=revision, torch_dtype=getattr(torch, dtype),
            attn_implementation=attn_implementation, device_map=device_map,
        ).eval()
        pixels = {k: v for k, v in (("min_pixels", min_pixels), ("max_pixels", max_pixels)) if v}
        self.processor = AutoProcessor.from_pretrained(name, revision=revision, **pixels)
        self.max_new_tokens = max_new_tokens
        self.num_calls = 0
        self.total_model_time_s = 0.0

    @classmethod
    def from_config(cls, cfg: dict) -> "QwenVL":
        return cls(**cfg["model"])

    def chat(self, messages: list[dict], max_new_tokens: int | None = None) -> str:
        """Generate the assistant reply for Qwen-format messages. Images (PIL or path)
        are taken from `{"type": "image", "image": ...}` items in order."""
        import torch

        images = [
            _to_pil(item["image"])
            for m in messages if isinstance(m["content"], list)
            for item in m["content"] if item.get("type") == "image"
        ]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=images or None, return_tensors="pt")
        inputs = inputs.to(self.model.device)
        start = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens or self.max_new_tokens, do_sample=False,
            )
        self.total_model_time_s += time.perf_counter() - start
        self.num_calls += 1
        new_tokens = out[:, inputs["input_ids"].shape[1]:]
        return self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()


def _to_pil(image: Image.Image | str | Path) -> Image.Image:
    return image if isinstance(image, Image.Image) else Image.open(image).convert("RGB")
