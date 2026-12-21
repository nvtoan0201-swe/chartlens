"""Image views shared by chart agents. Coordinates refer to pixel boundaries."""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image


@dataclass(frozen=True)
class View:
    image: Image.Image
    origin: tuple[float, float] = (0.0, 0.0)
    scale: int = 1

    def to_original(self, x: float, y: float) -> tuple[float, float]:
        """Map a point in this view to the input chart, including nested crops."""
        return self.origin[0] + x / self.scale, self.origin[1] + y / self.scale

    def metadata(self, image_id: int) -> dict:
        return {"image_id": image_id, "size": list(self.image.size),
                "origin": list(self.origin), "scale": self.scale}

    def validate(self, command: dict, limits: dict) -> None:
        """Check dimensions before allocating an image or counting a tool call."""
        width, height = self.image.size
        if command["action"] == "crop":
            box = command["box"]
            if not isinstance(box, list) or len(box) != 4 or any(type(v) is not int for v in box):
                raise ValueError("box must be [left, top, right, bottom] in integer pixels")
            left, top, right, bottom = box
            if not (0 <= left < right <= width and 0 <= top < bottom <= height):
                raise ValueError(f"crop must have positive area inside {width}x{height}")
            pixels = (right - left) * (bottom - top)
        elif command["action"] == "zoom":
            factor = command["factor"]
            if type(factor) is not int or not 2 <= factor <= limits["max_zoom"]:
                raise ValueError(f"factor must be an integer from 2 to {limits['max_zoom']}")
            pixels = width * height * factor ** 2
        else:
            raise ValueError("only crop and zoom are allowed")
        if pixels > limits["max_pixels"]:
            raise ValueError("result too large, crop a smaller region first")

    def apply(self, command: dict) -> View:
        """Execute a validated command. Only explicit image operations are available."""
        if command["action"] == "crop":
            left, top, right, bottom = command["box"]
            image = self.image.crop((left, top, right, bottom))
            return View(image, self.to_original(left, top), self.scale)
        if command["action"] == "zoom":
            factor = command["factor"]
            size = (self.image.width * factor, self.image.height * factor)
            image = self.image.resize(size, Image.Resampling.BICUBIC)
            return View(image, self.origin, self.scale * factor)
        raise ValueError("only crop and zoom are allowed")
