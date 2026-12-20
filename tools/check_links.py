"""Fail if any relative link or image in the Markdown files points at a missing file.

    python tools/check_links.py

Standard library only, so CI can run it without installing anything.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)\)|<img[^>]+src=\"([^\"]+)\"")


def broken_links() -> list[str]:
    problems = []
    for md in sorted(ROOT.rglob("*.md")):
        if any(part.startswith(".") or part in {"node_modules", ".venv"} for part in md.relative_to(ROOT).parts):
            continue
        for match in LINK.finditer(md.read_text(encoding="utf-8")):
            target = match.group(1) or match.group(2)
            if re.match(r"^[a-z]+:", target) or target.startswith("#"):
                continue  # web links and in-page anchors
            path = (md.parent / target.split("#")[0]).resolve()
            if not path.exists():
                problems.append(f"{md.relative_to(ROOT)}: {target}")
    return problems


if __name__ == "__main__":
    problems = broken_links()
    for p in problems:
        print("missing:", p)
    print(f"{len(problems)} broken links")
    sys.exit(1 if problems else 0)
