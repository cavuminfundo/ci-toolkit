#!/usr/bin/env python3
"""Scan Python test files for machine-specific paths that break CI portability (stdlib-only)."""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from detect_stacks import discover_python_test_paths  # noqa: E402

_IGNORED_DIRS = frozenset({
    ".venv",
    "venv",
    ".git",
    "node_modules",
    "__pycache__",
})
_PORTABILITY_RULES = (
    ("HARDCODED_HOME_PATH", re.compile(r"(?:/home/[A-Za-z0-9_.-]+(?:/|\b)|/Users/[A-Za-z0-9_.-]+(?:/|\b))")),
    ("HARDCODED_SKILLS_LIBRARY", re.compile(r"(?:~|/[^/\s]+)/skills_library/scripts/")),
)
_ALLOW_MARKER = "# portability: allow"


def _matches_any_glob(rel_path: str, globs: list[str]) -> bool:
    posix = PurePosixPath(rel_path)
    base = os.path.basename(rel_path)
    for pat in globs:
        if fnmatch.fnmatch(rel_path, pat) or fnmatch.fnmatch(base, pat) or posix.match(pat):
            return True
        if pat.startswith("**/") and fnmatch.fnmatch(rel_path, pat[3:]):
            return True
    return False


def _collect_py_files(root: Path, target_paths: list[str], ignore_globs: list[str]) -> list[tuple[str, Path]]:
    seen: set[str] = set()
    files: list[tuple[str, Path]] = []

    def _add_file(fpath: Path) -> None:
        if fpath.is_symlink() or fpath.suffix != ".py":
            return
        try:
            rel = fpath.resolve().relative_to(root).as_posix()
        except ValueError:
            return
        if rel in seen:
            return
        if ignore_globs and _matches_any_glob(rel, ignore_globs):
            return
        seen.add(rel)
        files.append((rel, fpath))

    for target in target_paths:
        cand = root / target
        if cand.is_symlink():
            continue
        if cand.is_file():
            _add_file(cand)
        elif cand.is_dir():
            for dirpath, dirnames, filenames in os.walk(cand, followlinks=False):
                dirnames[:] = sorted(
                    d for d in dirnames
                    if d not in _IGNORED_DIRS and not os.path.islink(os.path.join(dirpath, d))
                )
                for fname in sorted(filenames):
                    _add_file(Path(dirpath) / fname)

    files.sort(key=lambda item: item[0])
    return files


def scan_portability(
    repo_root: str | Path,
    paths: list[str] | None = None,
    ignore_globs: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Scan Python files under discovered or explicit paths for hardcoded host paths."""
    root = Path(repo_root).resolve()
    target_paths = list(paths) if paths is not None else discover_python_test_paths(root)
    globs = list(ignore_globs) if ignore_globs else []

    findings: list[dict[str, Any]] = []
    for rel, fpath in _collect_py_files(root, target_paths, globs):
        try:
            text = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if _ALLOW_MARKER in line:
                continue
            for rule_name, pattern in _PORTABILITY_RULES:
                if pattern.search(line):
                    findings.append({
                        "file": rel,
                        "line": lineno,
                        "rule": rule_name,
                        "snippet": line.strip()[:160],
                    })
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check Python test files for hardcoded host paths.")
    parser.add_argument("--repo", default=".", help="Path to repository root")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    findings = scan_portability(args.repo)
    if args.json:
        print(json.dumps(findings))
    else:
        for item in findings:
            print(f"{item['file']}:{item['line']}: {item['rule']}: {item['snippet']}")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
