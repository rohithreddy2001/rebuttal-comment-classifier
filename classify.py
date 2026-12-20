import json
import sys
from pathlib import Path
from typing import Optional

from src.engine import RebuttalClassifierEngine


def read_text_file(path_str: str) -> str:
    path = Path(path_str)
    if not path.is_file():
        print(f"Error: File not found: {path}", file=sys.stderr)
        sys.exit(1)
    # utf-8-sig handles both normal UTF-8 and files with a Windows UTF-8 BOM
    return path.read_text(encoding="utf-8-sig")


def main() -> None:
    if len(sys.argv) < 2 or len(sys.argv) > 3:
        print(
            "Usage: python classify.py <report.txt> [author_notes.txt]",
            file=sys.stderr,
        )
        sys.exit(1)

    report_text = read_text_file(sys.argv[1])
    author_notes: Optional[str] = read_text_file(sys.argv[2]) if len(sys.argv) == 3 else None

    engine = RebuttalClassifierEngine()
    results = engine.classify_report(report_text, author_notes)

    # Ensure Windows terminals don't crash on non-cp1252 characters
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    # Print ONLY valid JSON to stdout so `> out.json` stays clean
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()