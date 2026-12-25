from __future__ import annotations
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vaidh.documents import run_task1


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Vaidh Task 1 document extraction and OCR evaluation.")
    parser.add_argument("--pack", type=Path, default=PROJECT_ROOT.parent / "Applied_AI_Student_Pack")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "artifacts" / "task1")
    args = parser.parse_args()
    run_task1(args.pack, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
