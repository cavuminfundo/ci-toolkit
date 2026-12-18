#!/usr/bin/env python3
"""Offline repository stack detector and CI profile classifier (stdlib-only)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

_IGNORED_DIRS = frozenset({
    ".venv",
    "venv",
    ".git",
    "node_modules",
    "__pycache__",
})
_PY_TEST_DIRS = ("tests", "backend/tests", "apps/api/tests")
_PY_MANIFESTS = (
    "pyproject.toml",
    "requirements.txt",
    "backend/pyproject.toml",
    "apps/api/pyproject.toml",
    "backend/requirements.txt",
    "apps/api/requirements.txt",
)
_NODE_DIRS = (".", "frontend", "ui", "apps/dashboard")
_DOCKER_CANDIDATES = ("Dockerfile", "backend/Dockerfile", "frontend/Dockerfile")
_GITHUB_REMOTE_RE = re.compile(r"(?:^|[@/])github\.com[:/]([^/\s]+/[^/\s]+?)(?:\.git)?/?$", re.IGNORECASE)


def _is_test_filename(fname: str) -> bool:
    return (fname.startswith("test_") and fname.endswith(".py")) or fname.endswith("_test.py")


def _dir_has_python_tests(target_dir: Path) -> bool:
    for dirpath, dirnames, filenames in os.walk(target_dir, followlinks=False):
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in _IGNORED_DIRS and not os.path.islink(os.path.join(dirpath, d))
        )
        for fname in filenames:
            if _is_test_filename(fname) and not os.path.islink(os.path.join(dirpath, fname)):
                return True
    return False


def discover_python_test_paths(repo_root: str | Path) -> list[str]:
    """Return sorted relative POSIX paths for Python test dirs and scripts/test_*.py files."""
    root = Path(repo_root).resolve()
    found: set[str] = set()

    for rel_dir in _PY_TEST_DIRS:
        candidate = root / rel_dir
        if candidate.is_dir() and not candidate.is_symlink() and _dir_has_python_tests(candidate):
            found.add(rel_dir)

    scripts_dir = root / "scripts"
    if scripts_dir.is_dir() and not scripts_dir.is_symlink():
        try:
            entries = sorted(os.scandir(scripts_dir), key=lambda e: e.name)
        except OSError:
            entries = []
        for entry in entries:
            if _is_test_filename(entry.name) and not entry.is_symlink() and entry.is_file(follow_symlinks=False):
                found.add(f"scripts/{entry.name}")

    return sorted(found)


def _manifest_root_dir(manifest: str | None, test_paths: list[str]) -> str:
    if manifest is not None:
        parent = Path(manifest).parent.as_posix()
        return "." if parent in ("", ".") else parent
    for tp in test_paths:
        if tp.startswith("backend/"):
            return "backend"
        if tp.startswith("apps/api/"):
            return "apps/api"
    return "."


def _inspect_node_dir(root: Path, rel_dir: str) -> dict[str, Any] | None:
    pkg_path = (root / rel_dir) / "package.json"
    if not pkg_path.is_file() or pkg_path.is_symlink():
        return None
    try:
        data = json.loads(pkg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    scripts = data.get("scripts") if isinstance(data.get("scripts"), dict) else {}

    def _has_script(name: str) -> bool:
        val = scripts.get(name)
        return isinstance(val, str) and bool(val.strip())

    test_val = scripts.get("test")
    has_test = isinstance(test_val, str) and bool(test_val.strip()) and "no test specified" not in test_val.lower()
    return {
        "dir": rel_dir,
        "has_build": _has_script("build"),
        "has_typecheck": _has_script("typecheck") or _has_script("type-check"),
        "has_lint": _has_script("lint"),
        "has_test": has_test,
    }


def _detect_dockerfiles(root: Path) -> list[str]:
    dockerfiles: set[str] = set()
    for rel in _DOCKER_CANDIDATES:
        candidate = root / rel
        if candidate.is_file() and not candidate.is_symlink():
            dockerfiles.add(rel)

    apps_dir = root / "apps"
    if apps_dir.is_dir() and not apps_dir.is_symlink():
        try:
            entries = sorted(os.scandir(apps_dir), key=lambda e: e.name)
        except OSError:
            entries = []
        for entry in entries:
            if entry.name in _IGNORED_DIRS or entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
                continue
            df = Path(entry.path) / "Dockerfile"
            if df.is_file() and not df.is_symlink():
                dockerfiles.add(f"apps/{entry.name}/Dockerfile")

    return sorted(dockerfiles)


def _detect_ha(root: Path) -> bool:
    hacs = root / "hacs.json"
    if hacs.is_file() and not hacs.is_symlink():
        return True
    cc_dir = root / "custom_components"
    if not cc_dir.is_dir() or cc_dir.is_symlink():
        return False
    try:
        for entry in os.scandir(cc_dir):
            if entry.name in _IGNORED_DIRS or entry.is_symlink():
                continue
            if entry.is_dir(follow_symlinks=False):
                return True
    except OSError:
        return False
    return False


def detect_stacks(repo_root: str | Path) -> dict[str, Any]:
    """Detect all supported stacks present in repo_root."""
    root = Path(repo_root).resolve()
    stacks: list[str] = []

    manifest: str | None = None
    for rel_manifest in _PY_MANIFESTS:
        cand = root / rel_manifest
        if cand.is_file() and not cand.is_symlink():
            manifest = rel_manifest
            break

    test_paths = discover_python_test_paths(root)
    test_dir = next((p for p in _PY_TEST_DIRS if p in test_paths), None)
    python_info: dict[str, Any] | None = None
    if manifest is not None or test_paths:
        python_info = {
            "root_dir": _manifest_root_dir(manifest, test_paths),
            "manifest": manifest,
            "test_paths": test_paths,
            "test_dir": test_dir,
        }
        stacks.append("python")

    node_list: list[dict[str, Any]] = []
    for rel_dir in _NODE_DIRS:
        info = _inspect_node_dir(root, rel_dir)
        if info is not None:
            node_list.append(info)
    if node_list:
        stacks.append("node")

    docker_list = _detect_dockerfiles(root)
    if docker_list:
        stacks.append("docker")

    ha = _detect_ha(root)
    if ha:
        stacks.append("ha")

    has_node_actions = any(
        entry["has_build"] or entry["has_typecheck"] or entry["has_lint"] or entry["has_test"]
        for entry in node_list
    )
    has_code_or_tests = bool(test_paths) or has_node_actions or bool(docker_list) or ha

    return {
        "stacks": stacks,
        "python": python_info,
        "node": node_list,
        "docker": docker_list,
        "ha": ha,
        "has_code_or_tests": has_code_or_tests,
    }


def _parse_github_slug(root: Path) -> str | None:
    clean_env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}
    try:
        proc = subprocess.run(
            ["git", "remote", "-v"],
            cwd=root,
            env=clean_env,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 or not proc.stdout:
        return None

    fallback: str | None = None
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        remote_name, url = parts[0], parts[1]
        match = _GITHUB_REMOTE_RE.search(url)
        if not match:
            continue
        slug = match.group(1)
        if remote_name == "origin":
            return slug
        if fallback is None:
            fallback = slug
    return fallback


def classify_workspace_ci(repo_root: str | Path, github_is_private: bool | None = None) -> dict[str, Any]:
    """Classify a workspace CI profile offline without invoking gh or network calls."""
    root = Path(repo_root).resolve()
    info = detect_stacks(root)
    stacks = info["stacks"]

    if not (root / ".git").exists():
        return {
            "profile": "NON_GIT",
            "github_slug": None,
            "stacks": stacks,
            "reason": "No .git directory or worktree marker found",
        }

    slug = _parse_github_slug(root)
    if slug is None:
        return {
            "profile": "LOCAL_ONLY",
            "github_slug": None,
            "stacks": stacks,
            "reason": "No github.com git remote configured",
        }

    if not info["has_code_or_tests"]:
        return {
            "profile": "GITHUB_NO_CI",
            "github_slug": slug,
            "stacks": stacks,
            "reason": "No testable code, Node scripts, Dockerfiles, or HA stack detected",
        }

    no_tests_marker = root / ".agents" / "no_tests_ok"
    has_node_build = any(entry["has_build"] for entry in info["node"])
    if no_tests_marker.exists() and not no_tests_marker.is_symlink() and not has_node_build and not info["docker"]:
        return {
            "profile": "GITHUB_NO_CI",
            "github_slug": slug,
            "stacks": stacks,
            "reason": ".agents/no_tests_ok present without Node build or Dockerfile",
        }

    if github_is_private is False:
        return {
            "profile": "GITHUB_PUBLIC",
            "github_slug": slug,
            "stacks": stacks,
            "reason": "Public GitHub repository with CI-eligible stack",
        }
    if github_is_private is True:
        return {
            "profile": "GITHUB_PRIVATE_CI",
            "github_slug": slug,
            "stacks": stacks,
            "reason": "Private GitHub repository with CI-eligible stack",
        }
    return {
        "profile": "GITHUB_CI_UNKNOWN_VIS",
        "github_slug": slug,
        "stacks": stacks,
        "reason": "GitHub repository visibility unknown (offline classification)",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Detect repository stacks and classify CI profile offline.")
    parser.add_argument("--repo", default=".", help="Path to repository root")
    parser.add_argument("--classify", action="store_true", help="Classify offline CI profile")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    result = classify_workspace_ci(args.repo) if args.classify else detect_stacks(args.repo)
    if args.json:
        print(json.dumps(result))
    elif args.classify:
        print(
            f"profile={result['profile']} slug={result['github_slug'] or '-'} "
            f"stacks={','.join(result['stacks']) or '-'} reason={result['reason']}"
        )
    else:
        print(f"stacks={','.join(result['stacks']) or '-'} has_code_or_tests={result['has_code_or_tests']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
