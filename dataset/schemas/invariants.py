#!/usr/bin/env python3
"""CI entry point for all publication invariants."""

from __future__ import annotations

import json
import sys
from pathlib import Path


DATASET_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DATASET_ROOT))
sys.path.insert(0, str(DATASET_ROOT / "src"))

from scripts.validate_release import validate_release  # noqa: E402


def main() -> None:
    result = validate_release()
    print(json.dumps({"status": result["status"], "validation": result["validation"]}))


if __name__ == "__main__":
    main()
