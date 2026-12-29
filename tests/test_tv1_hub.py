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
from chartlens.tv1 import evaluate, publish_hub
from chartlens.tv1.hub import checked_dev_answers, checked_inputs, fetch_dev_answers, fetch_split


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


def dev_label(**changes):
    row = dict(id="001", split="dev", answer="6.20", unit="%", table_id="table1", chart_type="vertical_multi")
    return (json.dumps({**row, **changes}, separators=(",", ":")) + "\n").encode()


def test_filtered_dev_export_and_download(tmp_path, config, monkeypatch):
    settings = load_config(config)
    hub = settings["data"]["hub"]
    hub["public"] = True
    hub["dev"]["answers_sha256"] = sha256(dev_label()).hexdigest()
    config.write_text(yaml.safe_dump(settings), encoding="utf8")
    private = tmp_path / "private"
    private.mkdir()
    source = private / "dev.answers.jsonl"
    source.write_bytes(dev_label(reviewer="private", review_notes="internal", source="local"))
    (private / "test.answers.jsonl").write_bytes(b"private test data")
    payload = publish_hub.dev_answer_export(tmp_path, hub)
    assert payload == dev_label()
    source.write_bytes(dev_label(id="different"))
    other = sha256(source.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="question IDs"):
        publish_hub.dev_answer_export(tmp_path, {"dev": {**hub["dev"], "answers_sha256": other}})

    path = tmp_path / "dev.answers.jsonl"
    path.write_bytes(payload)

    def download(**kwargs):
        assert kwargs == dict(repo_id=hub["repo_id"], repo_type="dataset", filename=path.name,
                              revision=hub["revision"], token=False)
        return str(path)

    monkeypatch.delenv("CHARTLENS_DATASET", raising=False)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    assert fetch_dev_answers(config=config) == path
    assert not Path(hub["cache_dir"]).exists()
    path.write_bytes(dev_label(answer="6.21"))
    with pytest.raises(ValueError, match="Unexpected dev answer"):
        fetch_dev_answers(config=config)


@pytest.mark.parametrize(("payload", "count"), [
    (dev_label(split="test"), 1), (dev_label(reviewer="private"), 1),
    (dev_label(answer="NaN"), 1), (dev_label() * 2, 2), (b"", 1),
])
def test_dev_answers_reject_non_dev_or_unsafe_rows(payload, count):
    expected = {"count": count, "answers_sha256": sha256(payload).hexdigest()}
    with pytest.raises(ValueError):
        checked_dev_answers(payload, expected)


def test_evaluate_uses_dev_answers_only_on_request(tmp_path, monkeypatch):
    labels = tmp_path / "dev.answers.jsonl"
    labels.write_bytes(dev_label())
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(json.dumps(dict(qid="001", config="A", prediction=6.2)), encoding="utf8")
    output = tmp_path / "report.json"
    calls = []

    def fetch():
        calls.append("dev")
        return labels

    monkeypatch.setattr("chartlens.tv1.hub.fetch_dev_answers", fetch)
    args = ["evaluate", "--configs", "A", "--predictions", str(predictions), "--out", str(output)]
    monkeypatch.setattr(sys, "argv", args + ["--answers", str(labels)])
    evaluate.main()
    assert not calls
    monkeypatch.setattr(sys, "argv", args + ["--dev-from-hub"])
    evaluate.main()
    assert calls == ["dev"]
    assert json.loads(output.read_text(encoding="utf8"))["metrics"]["A"]["overall"]["correct_n"] == 1
    monkeypatch.setattr(sys, "argv", args + ["--answers", str(labels), "--dev-from-hub"])
    with pytest.raises(SystemExit):
        evaluate.main()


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
    cell = colab_cell("from chartlens.tv1.hub import fetch_split")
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


def test_colab_scores_saved_dev_predictions(tmp_path, monkeypatch):
    labels = tmp_path / "dev.answers.jsonl"
    labels.write_bytes(dev_label())
    monkeypatch.setattr("chartlens.tv1.hub.fetch_dev_answers", lambda: labels)
    for name in "AD":
        folder = tmp_path / f"{name}_dev"
        folder.mkdir()
        row = dict(qid="001", config=name, prediction=6.2)
        (folder / "predictions.jsonl").write_text(json.dumps(row), encoding="utf8")
    env = {"RUNS": str(tmp_path)}
    exec(colab_cell("from chartlens.tv1.hub import fetch_dev_answers"), env)
    for name in "AD":
        assert env["dev_report"]["metrics"][name]["overall"]["correct_n"] == 1


def test_disallow_extras_and_traversal(tmp_path):
    path = tmp_path / "dev.zip"
    for extra in ("../oops.txt", "private/answers.jsonl"):
        expected = archive(path, "dev", extra=extra)
        with pytest.raises(ValueError, match="Unexpected"):
            checked_inputs(path.read_bytes(), "dev", expected)
    expected = archive(path, "dev", qid="../oops")
    with pytest.raises(ValueError, match="Invalid"):
        checked_inputs(path.read_bytes(), "dev", expected)


@pytest.mark.parametrize("include_labels", [False, True])
def test_new_private_dataset_only_contains_approved_inputs(tmp_path, config, monkeypatch, include_labels):
    class API:
        def create_repo(self, name, **kwargs):
            assert name == "demo/chart-v7"
            assert kwargs == dict(private=True, exist_ok=False, repo_type="dataset")

        def create_commit(self, **kwargs):
            files = {op.path_in_repo: op.path_or_fileobj for op in kwargs["operations"]}
            expected = {"README.md", "dev.zip", "test.zip"}
            if include_labels:
                expected.add("dev.answers.jsonl")
                assert files["dev.answers.jsonl"] == dev_label()
                (tmp_path / "dev.answers.jsonl").write_bytes(files["dev.answers.jsonl"])
            assert files.keys() == expected
            return SimpleNamespace(oid="b" * 40)

    def download(**kwargs):
        assert kwargs["revision"] == "b" * 40 and kwargs["force_download"]
        return tmp_path / kwargs["filename"]

    (tmp_path / "private").mkdir()
    settings = load_config(config)
    settings["data"]["hub"]["dev"]["answers_sha256"] = sha256(dev_label()).hexdigest()
    config.write_text(yaml.safe_dump(settings), encoding="utf8")
    (tmp_path / "private/dev.answers.jsonl").write_bytes(dev_label(review_notes="internal"))
    (tmp_path / "private/test.answers.jsonl").write_bytes(b"never publish")
    (tmp_path / "private/sha256.json").write_text("{}", encoding="utf8")
    (tmp_path / "private/answers.jsonl").write_text("never publish", encoding="utf8")
    monkeypatch.setattr(publish_hub, "HfApi", lambda token: API())
    monkeypatch.setattr(publish_hub, "hf_hub_download", download)
    assert publish_hub.publish(tmp_path, "demo/chart-v7", config=config,
                               include_dev_answers=include_labels) == "b" * 40
