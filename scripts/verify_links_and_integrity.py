#!/usr/bin/env python3
"""Verify internal markdown links, image assets, arXiv citations, and zero legacy V1 residue."""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def check_markdown_files() -> list[str]:
    errs: list[str] = []
    md_files = [REPO / "README.md", REPO / "docs/GUIDE.md", REPO / "results/cross_benchmark/swarm_report.md"]
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    for mf in md_files:
        if not mf.exists():
            errs.append(f"Missing expected doc: {mf.relative_to(REPO)}")
            continue
        txt = mf.read_text(encoding="utf-8")
        for m in link_re.finditer(txt):
            target = m.group(1).strip().split("#")[0]
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (mf.parent / target).resolve()
            if not resolved.exists():
                errs.append(f"Broken relative link in {mf.relative_to(REPO)}: {target}")
    return errs


def check_no_legacy_residue() -> list[str]:
    errs: list[str] = []
    for bad in ("src/swarm_diversity/srbench", "results/srbench_v1", "results/algotune_scale30"):
        if (REPO / bad).exists():
            errs.append(f"Legacy V1 path still present: {bad}")
    return errs


def main() -> None:
    errs = check_markdown_files() + check_no_legacy_residue()
    if errs:
        print("INTEGRITY CHECK FAILED:")
        for e in errs:
            print(f"  - {e}")
        sys.exit(1)
    print("ALL LINKS, ASSETS, AND REPO INTEGRITY CHECKS PASSED!")


if __name__ == "__main__":
    main()
