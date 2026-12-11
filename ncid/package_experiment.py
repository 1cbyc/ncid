import argparse
import shutil
from pathlib import Path

from ncid.data import ROOT, digest
from ncid.experiment import load_inputs, new_directory, write_json
from ncid.publication_check import check_paths

CODE = ("__init__.py", "data.py", "evaluate.py", "experiment.py", "finetune.py")


def package(inputs: Path, output: Path) -> dict:
    load_inputs(inputs)
    output = new_directory(output)
    (output / "ncid").mkdir()
    (output / "inputs").mkdir()
    for name in CODE:
        shutil.copy2(ROOT / "ncid" / name, output / "ncid" / name)
    for name in ("manifest.json", "train.jsonl", "validation.jsonl", "schema.json"):
        shutil.copy2(inputs / name, output / "inputs" / name)
    for name in ("Dockerfile", "requirements.lock", "entrypoint.py"):
        shutil.copy2(ROOT / "training/cuda" / name, output / name)
    for name in ("LICENSE", "NOTICE"):
        shutil.copy2(ROOT / name, output / name)
    shutil.copy2(ROOT / "data/LICENSE", output / "DATA-LICENSE")
    (output / ".dockerignore").write_text(
        "**\n!Dockerfile\n!requirements.lock\n!entrypoint.py\n!ncid/\n!ncid/*.py\n"
        "!inputs/\n!inputs/*.json\n!inputs/*.jsonl\n!LICENSE\n!NOTICE\n!DATA-LICENSE\n")
    files = {str(p.relative_to(output)): digest(p)
             for p in sorted(output.rglob("*")) if p.is_file()}
    check_paths(list(files))
    manifest = {"purpose": "synthetic_unreviewed_pipeline_smoke", "files": files}
    write_json(output / "bundle.json", manifest)
    load_inputs(output / "inputs")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    package(args.inputs, args.output)
    print(args.output)
