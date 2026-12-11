import json
from pathlib import Path

import pytest

from ncid import experiment
from ncid.data import digest


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, "EXPERIMENT_ROOT", tmp_path)
    folder = tmp_path / "inputs"
    experiment.prepare(folder)
    return folder


def test_prepared_inputs_exclude_test_and_challenge(prepared):
    manifest, rows = experiment.load_inputs(prepared)
    assert len(rows) == 144
    assert {r["split"] for r in rows} == {"train", "validation"}
    assert set(manifest["files"]) == {"train.jsonl", "validation.jsonl", "schema.json"}


def test_modified_input_is_rejected(prepared):
    with (prepared / "train.jsonl").open("a") as stream:
        stream.write("{}\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        experiment.load_inputs(prepared)


def test_test_record_rejected_even_with_updated_hash(prepared):
    path = prepared / "train.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["split"] = "test"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    manifest = json.loads((prepared / "manifest.json").read_text())
    manifest["files"][path.name] = digest(path)
    experiment.write_json(prepared / "manifest.json", manifest)
    with pytest.raises(ValueError, match="split differs"):
        experiment.load_inputs(prepared)


def test_group_overlap_rejected(prepared):
    _, rows = experiment.load_inputs(prepared)
    train = next(r for r in rows if r["split"] == "train")
    valid = next(r for r in rows if r["split"] == "validation")
    valid["scenario_group"] = train["scenario_group"]
    with pytest.raises(ValueError, match="crosses splits"):
        experiment.check_records(rows, json.loads((prepared / "schema.json").read_text()))


def test_output_protection(prepared, tmp_path):
    with pytest.raises(FileExistsError):
        experiment.new_directory(prepared)
    with pytest.raises(ValueError, match="inside artifacts"):
        experiment.new_directory(tmp_path.parent / "reports")
    (tmp_path / "escape").symlink_to(tmp_path.parent, target_is_directory=True)
    with pytest.raises(ValueError, match="inside artifacts"):
        experiment.new_directory(tmp_path / "escape" / "unwanted")


def test_runner_never_reads_original_dataset(prepared, monkeypatch):
    read = experiment.read_records

    def restricted(path=None):
        assert path is not None and path.parent == prepared
        return read(path)

    monkeypatch.setattr(experiment, "read_records", restricted)
    output = prepared.parent / "run"
    report = experiment.run(prepared, output, "lexical", "cpu", 42)
    assert set(report["models"]) == {"majority", "tfidf"}
    assert len(report["models"]["tfidf"]["predictions"]) == 24
    assert (output / "files.json").is_file()
    with pytest.raises(FileExistsError):
        experiment.run(prepared, output, "lexical", "cpu", 42)


def test_training_bundle_is_allowlisted(prepared, monkeypatch):
    from ncid import package_experiment
    output = prepared.parent / "bundle"
    package_experiment.package(prepared, output)
    files = {str(p.relative_to(output)) for p in output.rglob("*") if p.is_file()}
    assert "inputs/train.jsonl" in files
    assert "requirements.lock" in files
    assert not any("test.jsonl" in p or "pilot.jsonl" in p or "operations" in p for p in files)
    assert "AGENTS.md" not in files
    assert "data" not in {p.parts[0] for p in map(Path, files)}
    experiment.load_inputs(output / "inputs")
