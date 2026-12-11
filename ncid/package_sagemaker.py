import argparse
import json
import shutil
from pathlib import Path

from ncid.data import ROOT, digest
from ncid.experiment import load_inputs, write_json
from ncid.package_experiment import package
from ncid.sagemaker_entrypoint import verify_cache


def package_training(inputs: Path, snapshot: Path, output: Path) -> dict:
    manifest, _ = load_inputs(inputs)
    pin = manifest["encoder"]
    if snapshot.name != pin["revision"] or not snapshot.is_dir():
        raise ValueError("Expected the pinned encoder snapshot directory")
    package(inputs, output)
    shutil.copy2(ROOT / "ncid/sagemaker_entrypoint.py", output / "ncid/sagemaker_entrypoint.py")
    shutil.copy2(ROOT / "training/sagemaker/Dockerfile", output / "Dockerfile")
    model_root = output / "model-cache" / ("models--" + pin["model_id"].replace("/", "--"))
    destination = model_root / "snapshots" / pin["revision"]
    expected = {"model.safetensors", "tokenizer_config.json", "special_tokens_map.json",
                "sentencepiece.bpe.model", "config.json", "config_sentence_transformers.json",
                "tokenizer.json", "sentence_bert_config.json", "unigram.json", "modules.json",
                "1_Pooling/config.json"}
    for name in sorted(expected):
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(snapshot / name, target)
    files = {str(p.relative_to(output / "model-cache")): digest(p)
             for p in sorted(destination.rglob("*")) if p.is_file()}
    write_json(output / "model-cache.json", files)
    verify_cache(output / "model-cache.json", output / "model-cache")
    (output / ".dockerignore").write_text(
        "**\n!Dockerfile\n!requirements.lock\n!ncid/\n!ncid/*.py\n!inputs/\n"
        "!inputs/*.json\n!inputs/*.jsonl\n!model-cache/\n!model-cache/**\n"
        "!model-cache.json\n!LICENSE\n!NOTICE\n!DATA-LICENSE\n")
    bundle = {"purpose": manifest["purpose"], "encoder": pin,
              "files": {str(p.relative_to(output)): digest(p)
                        for p in sorted(output.rglob("*"))
                        if p.is_file() and p.name != "bundle.json"}}
    write_json(output / "bundle.json", bundle)
    return bundle


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = package_training(args.inputs, args.snapshot, args.output)
    print(json.dumps({"path": str(args.output), "files": len(result["files"])}))
