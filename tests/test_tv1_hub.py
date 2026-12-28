"""Exercise the Hugging Face handoff with synthetic inputs and no network."""

from hashlib import sha256
import json
from pathlib import Path
import shlex
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import huggingface_hub
import pytest
import yaml

from chartlens.config import load_config
from chartlens.schema import Sample, load_samples
from chartlens.tv1 import publish_hub
from chartlens.tv1.hub import checked_inputs, fetch_split


def archive(path, split, extra=None, qid="001"):
    q = dict(id=qid, image=f"{qid}.png", question="Giá trị là bao nhiêu?")
    r = dict(qid=qid, image=q["image"], question=q["question"], split=split)
    with ZipFile(path, "w") as z:
        z.writestr("questions.jsonl", json.dumps(q))
        z.writestr("questions.runner.jsonl", json.dumps(r))
        z.writestr("images/" + q["image"], b"example")
        if extra:
            z.writestr(extra, "private")
    return dict(count=1, sha256=sha256(path.read_bytes()).hexdigest())


@pytest.fixture
def config(tmp_path):
    settings = dict(repo_id="demo/chart-v7", revision="a" * 40, cache_dir=str(tmp_path / "cache"))
    for split in ["dev", "test"]:
        settings[split] = archive(tmp_path / f"{split}.zip", split)
    path = tmp_path / "settings.yaml"
    path.write_text(yaml.safe_dump({"data": {"hub": settings}}), encoding="utf8")
    return path


@pytest.mark.parametrize("split", ["dev", "test"])
def test_hub_loader_and_cache(tmp_path, split, config, monkeypatch):
    def download(**kwargs):
        assert kwargs == dict(repo_id="demo/chart-v7", repo_type="dataset", filename=f"{split}.zip",
                              revision="a" * 40, token=None)
        return str(tmp_path / kwargs["filename"])

    monkeypatch.delenv("CHARTLENS_DATASET", raising=False)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    folder = fetch_split(split, config=config)
    sample, = load_samples(folder / "questions.runner.jsonl", folder / "images", split)
    assert sample.qid == "001"
    image = Path(sample.image)
    image.write_bytes(b"stale")
    assert fetch_split(split, config=config) == folder
    assert image.read_bytes() == b"example"
    (tmp_path / f"{split}.zip").write_bytes(b"wrong release")
    with pytest.raises(ValueError, match="Unexpected"):
        fetch_split(split, config=config)
    assert image.read_bytes() == b"example"


def test_public_hub_and_mirror(tmp_path, config, monkeypatch):
    settings = load_config(config)
    settings["data"]["hub"]["public"] = True
    config.write_text(yaml.safe_dump(settings), encoding="utf8")
    requests = []

    def download(**kwargs):
        requests.append(kwargs)
        return tmp_path / kwargs["filename"]

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.delenv("CHARTLENS_DATASET", raising=False)
    fetch_split(config=config)
    assert requests[0]["token"] is False
    assert requests[0]["revision"] == "a" * 40
    monkeypatch.setenv("CHARTLENS_DATASET", "team/mirror")
    fetch_split(config=config)
    assert requests[1]["repo_id"] == "team/mirror"
    assert requests[1]["revision"] is None and requests[1]["token"] is None


def colab_cell(contains):
    notebook = Path(__file__).parents[1] / "notebooks/chartlens_colab.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf8"))["cells"]
    return next("".join(c["source"]) for c in cells
                if c["cell_type"] == "code" and contains in "".join(c["source"]))


def test_colab_defaults_to_main(monkeypatch):
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(drive=None))
    env = {}
    exec(colab_cell("CODE_SOURCE = "), env)
    assert env["CODE_SOURCE"] == "main"


def test_colab_preview_keeps_test_separate(tmp_path, config, monkeypatch):
    cell = colab_cell("from chartlens.tv1.hub import")
    downloads = []

    def download(**kwargs):
        downloads.append(kwargs["filename"])
        return tmp_path / kwargs["filename"]

    monkeypatch.chdir(tmp_path)
    Path("configs").mkdir()
    config.rename("configs/default.yaml")
    monkeypatch.delenv("CHARTLENS_DATASET", raising=False)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(Sample, "load_image", lambda sample: Path(sample.image).read_bytes())
    preview = []
    env = {"DRIVE_DIR": "My Drive", "display": preview.append}
    exec(cell, env)
    assert preview == [b"example"] and downloads == ["dev.zip"]
    test_samples, test_args = env["load_split"]("test")
    assert downloads == ["dev.zip", "test.zip"]
    for split, samples, command in [("dev", env["samples"], env["COMMON"]), ("test", test_samples, test_args)]:
        flag, *overrides = shlex.split(command)
        assert flag == "--set"
        cfg = load_config("configs/default.yaml", overrides)
        assert cfg["run"]["output_dir"] == "My Drive/runs/v7-r3-reviewed"
        assert load_samples(cfg["data"]["questions"], cfg["data"]["image_root"], split) == samples


def test_disallow_extras_and_traversal(tmp_path):
    path = tmp_path / "dev.zip"
    for extra in ("../oops.txt", "private/answers.jsonl"):
        expected = archive(path, "dev", extra=extra)
        with pytest.raises(ValueError, match="Unexpected"):
            checked_inputs(path.read_bytes(), "dev", expected)
    expected = archive(path, "dev", qid="../oops")
    with pytest.raises(ValueError, match="Invalid"):
        checked_inputs(path.read_bytes(), "dev", expected)


def test_new_private_dataset_only_contains_approved_inputs(tmp_path, config, monkeypatch):
    class API:
        def create_repo(self, name, **kwargs):
            assert name == "demo/chart-v7"
            assert kwargs == dict(private=True, exist_ok=False, repo_type="dataset")

        def create_commit(self, **kwargs):
            assert [op.path_in_repo for op in kwargs["operations"]] == ["README.md", "dev.zip", "test.zip"]
            return SimpleNamespace(oid="b" * 40)

    def download(**kwargs):
        assert kwargs["revision"] == "b" * 40 and kwargs["force_download"]
        return tmp_path / kwargs["filename"]

    (tmp_path / "private").mkdir()
    (tmp_path / "private/sha256.json").write_text("{}", encoding="utf8")
    (tmp_path / "private/answers.jsonl").write_text("never publish", encoding="utf8")
    monkeypatch.setattr(publish_hub, "HfApi", lambda token: API())
    monkeypatch.setattr(publish_hub, "hf_hub_download", download)
    assert publish_hub.publish(tmp_path, "demo/chart-v7", config=config) == "b" * 40
