from pathlib import Path

import pytest

from scripts.download_hf_snapshot_get import safe_destination


def test_safe_destination_accepts_nested_repository_path(tmp_path: Path) -> None:
    assert (
        safe_destination(tmp_path, "tokenizer/config.json")
        == (tmp_path / "tokenizer/config.json").resolve()
    )


def test_safe_destination_rejects_path_traversal(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsafe repository path"):
        safe_destination(tmp_path, "../outside.bin")
