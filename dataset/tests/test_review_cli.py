from pathlib import Path


def test_review_cli_exists() -> None:
    assert Path("tools/human_review_cli.py").exists()
