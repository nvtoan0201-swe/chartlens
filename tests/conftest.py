import pytest
from PIL import Image

from chartlens.io import write_jsonl
from chartlens.schema import load_samples


class FakeModel:
    """Stands in for QwenVL: returns queued replies in order."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.num_calls = 0

    def ask(self, image, prompt, **kwargs):
        self.num_calls += 1
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


@pytest.fixture
def samples(tmp_path):
    (tmp_path / "img").mkdir()
    rows = []
    for i in range(3):
        Image.new("RGB", (32, 32), "white").save(tmp_path / "img" / f"{i}.png")
        rows.append({"qid": f"q{i}", "image": f"{i}.png", "question": "Value?",
                     "chart_type": "vertical_grouped", "split": "dev" if i < 2 else "test"})
    write_jsonl(tmp_path / "questions.jsonl", rows)
    return load_samples(tmp_path / "questions.jsonl", tmp_path / "img", split="all")
