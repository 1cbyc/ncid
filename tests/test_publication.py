import pytest

from ncid.publication_check import check_markdown, check_paths


@pytest.mark.parametrize("path", ["docs/operations/private.md", "space/docs/operations/runbook.md",
                                  "dataset/review-work/review.csv", "space/.env", ".venv/bin/python",
                                  "AGENTS.md", "space/AGENTS.md", "docs/ROADMAP.md",
                                  "dataset/docs/ROADMAP.md"])
def test_private_paths_cannot_ship(path):
    with pytest.raises(ValueError):
        check_paths([path])


def test_public_paths_and_private_links():
    check_paths(["docs/architecture/adr-001-grouped-evaluation.md", "data/pilot.jsonl"])
    with pytest.raises(ValueError):
        check_markdown("[Runbook](docs/operations/private.md)", "README.md")
