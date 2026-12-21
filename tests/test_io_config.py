import pytest

from chartlens.config import load_config
from chartlens.io import append_jsonl, completed_ids, read_jsonl, write_jsonl
from chartlens.schema import load_samples


def test_jsonl_roundtrip_and_truncated_line(tmp_path):
    path = tmp_path / "out.jsonl"
    write_jsonl(path, [{"qid": "1", "q": "Giá trị?"}])
    append_jsonl(path, {"qid": "2"})
    with open(path, "a") as f:
        f.write('{"qid": "3", "pred')  # simulated crash mid-write
    assert [r["qid"] for r in read_jsonl(path)] == ["1", "2"]
    assert completed_ids(path) == {"1", "2"}
    assert completed_ids(tmp_path / "missing.jsonl") == set()


def test_load_samples_filters_split_and_resolves_paths(samples, tmp_path):
    dev = load_samples(tmp_path / "questions.jsonl", tmp_path / "img", split="dev")
    assert [s.qid for s in dev] == ["q0", "q1"]
    assert dev[0].image == str(tmp_path / "img" / "0.png")
    assert len(samples) == 3


def test_config_overrides():
    cfg = load_config("configs/default.yaml", ["model.max_new_tokens=16", "run.output_dir=/tmp/x", "new.key=true"])
    assert cfg["model"]["max_new_tokens"] == 16
    assert cfg["model"]["name"] == "Qwen/Qwen2.5-VL-3B-Instruct"
    assert cfg["run"]["output_dir"] == "/tmp/x"
    assert cfg["new"]["key"] is True


def test_v7_split_file(samples, tmp_path):
    path = tmp_path / "dev.jsonl"
    row = {"id": "001", "image": "0.png", "question": "Giá trị?"}
    write_jsonl(path, [row])
    sample, = load_samples(path, tmp_path / "img", "dev")
    assert sample.qid == "001" and sample.split == "dev" and sample.chart_type is None
    write_jsonl(path, [row, row])
    with pytest.raises(ValueError, match="duplicate id"):
        load_samples(path, tmp_path / "img")
    path.write_text('{"id":', encoding="utf-8")
    with pytest.raises(ValueError, match="dev.jsonl:1"):
        load_samples(path, tmp_path / "img")


@pytest.mark.parametrize("split", ["dev", "test"])
def test_v7_cli_uses_selected_split(split, tmp_path, monkeypatch):
    from PIL import Image
    from chartlens import run
    from conftest import FakeModel

    root = tmp_path / split
    (root / "images").mkdir(parents=True)
    Image.new("RGB", (10, 10)).save(root / "images" / "demo.png")
    write_jsonl(root / "questions.jsonl", [
        {"id": "001", "image": "demo.png", "question": "Giá trị là bao nhiêu?"}
    ])
    cfg = load_config("configs/default.yaml")
    for key in ("image_root", "questions"):
        cfg["data"][key] = cfg["data"][key].replace("data/", tmp_path.as_posix() + "/")
    model = FakeModel("6,2")
    model.total_model_time_s = 0
    monkeypatch.setattr(run, "load_config", lambda *a: cfg)
    monkeypatch.setattr(run, "start_run", lambda *a: tmp_path)
    monkeypatch.setattr(run, "load_model", lambda *a: model)
    run.main(["--pipeline", "A", "--split", split])
    row, = read_jsonl(tmp_path / "predictions.jsonl", strict=True)
    assert (row["id"], row["prediction"], row["config"]) == ("001", 6.2, "A")


def test_start_run_refuses_resume_with_different_model(tmp_path):
    from chartlens.runner import start_run

    cfg = load_config("configs/default.yaml")
    start_run(tmp_path / "run", cfg)
    assert (tmp_path / "run" / "env.json").exists()
    start_run(tmp_path / "run", cfg)  # same settings: resume is fine
    cfg["model"]["max_pixels"] = 1
    with pytest.raises(SystemExit):
        start_run(tmp_path / "run", cfg)
