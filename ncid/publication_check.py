import re
import subprocess
from pathlib import Path

from ncid.data import ROOT

PRIVATE_PARTS = {"operations", "review-work", ".venv", ".venv-core", ".git", "__pycache__", "node_modules", ".wrangler"}
PRIVATE_FILENAMES = {"AGENTS.md", "ROADMAP.md"}
PUBLIC_DOCUMENTS = (
    "ANNOTATION.md", "DATASET-CARD.md", "DATASET-CARD-v0.2.md", "LICENSING-PROPOSAL.md", "REVIEW-STARTER.md",
    "RESULTS.md", "BENCHMARK-v0.2.md", "MODEL-CARD.md",
    "architecture/README.md", "architecture/adr-001-grouped-evaluation.md",
    "architecture/adr-002-public-artifacts.md", "architecture/adr-003-verification-and-release.md",
    "architecture/adr-004-isolated-training-experiments.md",
    "architecture/adr-005-review-workbench-and-edge-demo.md",
    "architecture/adr-006-v0.2-benchmark-entities-and-dual-domain-edge.md",
)
PUBLIC_CODE = (
    "__init__.py", "app.py", "data.py", "evaluate.py", "package_release.py", "predict.py",
    "publication_check.py", "review.py", "verify_release.py",
)
PUBLIC_WEB = ("index.html", "style.css", "app.js")
PUBLIC_REPORTS = ("evaluation.json", "selection.json", "validation.json")
PUBLIC_DATA = ("pilot.jsonl", "scenarios.tsv", "schema.json", "encoder-revision.json", "LICENSE")


def check_paths(paths: list[str]) -> None:
    for name in paths:
        path = Path(name)
        if (PRIVATE_PARTS.intersection(path.parts) or path.name in PRIVATE_FILENAMES
                or path.name.startswith(".env")):
            raise ValueError(f"Private path in publication: {name}")


def check_markdown(text: str, name: str) -> None:
    if re.search(r"(?:\]\([^)]*|`)docs/operations/[^)`\s]+", text):
        raise ValueError(f"Public document links to private operational material: {name}")


def check_git() -> int:
    paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    paths = [path for path in paths if path]
    check_paths(paths)
    for name in paths:
        if name.endswith(".md"):
            blob = subprocess.check_output(["git", "show", f":{name}"], cwd=ROOT).decode()
            check_markdown(blob, name)
    commits = subprocess.check_output(
        ["git", "rev-list", "--all"], cwd=ROOT).decode().splitlines()
    for commit in commits:
        historical_paths = subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", commit], cwd=ROOT).decode().splitlines()
        check_paths(historical_paths)
    return len(paths)


if __name__ == "__main__":
    print(f"Publication check passed for {check_git()} tracked files.")
