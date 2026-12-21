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


def test_start_run_refuses_resume_with_different_model(tmp_path):
    import pytest

    from chartlens.runner import start_run

    cfg = load_config("configs/default.yaml")
    start_run(tmp_path / "run", cfg)
    assert (tmp_path / "run" / "env.json").exists()
    start_run(tmp_path / "run", cfg)  # same settings: resume is fine
    cfg["model"]["max_pixels"] = 1
    with pytest.raises(SystemExit):
        start_run(tmp_path / "run", cfg)
