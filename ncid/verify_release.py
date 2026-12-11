import json
import re
from pathlib import Path

from ncid.data import digest
from ncid.publication_check import check_paths


def verify(target: Path) -> dict:
    target = target.resolve()
    manifest = json.loads((target / "manifest.json").read_text())
    if not isinstance(manifest, dict):
        raise TypeError("Release manifest must be an object")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Release manifest must contain a nonempty file map")
    for name, checksum in files.items():
        if (not isinstance(name, str) or Path(name).is_absolute()
                or ".." in Path(name).parts or "\\" in name
                or not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum)):
            raise ValueError("Invalid manifest path or checksum")
    check_paths(list(files))
    entries = list(target.rglob("*"))
    if any(path.is_symlink() for path in entries):
        raise ValueError("Release bundles must not contain symbolic links")
    actual = {str(path.relative_to(target)) for path in entries if path.is_file()}
    if actual != set(files) | {"manifest.json"}:
        raise ValueError("Release contains missing or unlisted files")
    for name, checksum in files.items():
        if digest(target / name) != checksum:
            raise ValueError(f"Release checksum mismatch: {name}")
    for folder in ("dataset", "space"):
        if digest(target / folder / "data/pilot.jsonl") != manifest["dataset_sha256"]:
            raise ValueError("Packaged dataset differs from manifest")
    if (manifest.get("review_status") != "owner_reviewed"
            or manifest.get("human_reviewed_records", 0) <= 0):
        raise ValueError("Pilot release must record owner review metadata")
    return {"files": len(files), "dataset_sha256": manifest["dataset_sha256"], "verified": True}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.path), indent=2))
