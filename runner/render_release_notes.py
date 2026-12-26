#!/usr/bin/env python3
"""Render GitHub Release title and Markdown body from a SemVer version.json manifest.

Pure Python standard-library helper used by `.github/workflows/github-release.yml`.
Exit codes:
  0: Matching release entry rendered and written.
  1: Invalid tag or unreadable/malformed JSON manifest.
  3: Manifest file not found or tag version absent (caller should fall back to --generate-notes).
"""

from __future__ import annotations

import argparse
import errno
import json
import os
from pathlib import Path
import re
import stat
import sys

TAG_RE = re.compile(r"^v[0-9A-Za-z][0-9A-Za-z._-]*$")
MANIFEST_REL_RE = re.compile(r"^[0-9A-Za-z._/-]+$")
FALLBACK_EXIT_CODE = 3
MAX_MANIFEST_BYTES = 5 * 1024 * 1024
_READ_CHUNK_BYTES = 65536


def validate_tag(tag: str) -> str:
    cleaned = tag.strip()
    if not cleaned or ".." in cleaned or not TAG_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid release tag: {tag!r}")
    return cleaned


def is_prerelease(tag: str) -> bool:
    return "-" in validate_tag(tag)


def _format_change_item(item: object) -> str | None:
    if isinstance(item, dict):
        text = str(item.get("text") or "").strip()
        if not text:
            return None
        category = str(item.get("category") or "").strip()
        module = str(item.get("module") or "").strip()
        prefix_parts: list[str] = []
        if category:
            prefix_parts.append(f"**[{category}]**")
        if module:
            prefix_parts.append(f"(`{module}`)")
        if prefix_parts:
            return f"- {' '.join(prefix_parts)}: {text}"
        return f"- {text}"
    text = str(item or "").strip()
    return f"- {text}" if text else None


def _render_markdown(entry: dict[str, object]) -> str:
    sections: list[str] = []

    codename = str(entry.get("codename") or "").strip()
    if codename:
        sections.append(f"> **Codename:** {codename}")

    description = str(entry.get("description") or "").strip()
    if description:
        sections.append(description)

    highlights = entry.get("highlights")
    if isinstance(highlights, list):
        items = [f"- {str(h).strip()}" for h in highlights if str(h or "").strip()]
        if items:
            sections.append("## Highlights\n\n" + "\n".join(items))

    changes = entry.get("changes")
    if isinstance(changes, list):
        items = [line for item in changes if (line := _format_change_item(item))]
        if items:
            sections.append("## Changes\n\n" + "\n".join(items))

    breaking = entry.get("breaking_changes")
    if isinstance(breaking, list):
        items = [f"- {str(b).strip()}" for b in breaking if str(b or "").strip()]
        if items:
            sections.append("## Breaking Changes\n\n" + "\n".join(items))
    elif isinstance(breaking, str) and breaking.strip():
        sections.append("## Breaking Changes\n\n" + breaking.strip())

    migration = entry.get("migration_notes")
    if isinstance(migration, list):
        items = [f"- {str(m).strip()}" for m in migration if str(m or "").strip()]
        if items:
            sections.append("## Migration Notes\n\n" + "\n".join(items))
    elif isinstance(migration, str) and migration.strip():
        sections.append("## Migration Notes\n\n" + migration.strip())

    return "\n\n".join(sections).strip() + "\n"


def _validate_manifest_path(manifest_path: Path, repo_root: Path | None = None) -> Path:
    raw = str(manifest_path)
    if not raw or "\x00" in raw or ".." in manifest_path.parts or ".." in raw.split("/"):
        raise ValueError(f"Invalid manifest path: {raw!r}")
    if repo_root is None:
        return manifest_path
    if (
        raw == "."
        or not manifest_path.parts
        or raw.startswith(("/", "-"))
        or manifest_path.is_absolute()
        or not MANIFEST_REL_RE.fullmatch(raw)
    ):
        raise ValueError(f"Invalid relative manifest path: {raw!r}")
    try:
        root_real = repo_root.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"Invalid repository root {str(repo_root)!r}: {exc}") from exc
    if not root_real.is_dir():
        raise ValueError(f"Repository root is not a directory: {str(repo_root)!r}")
    current = root_real
    for part in manifest_path.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"Refusing symlink component in manifest path: {raw!r}")
    candidate = root_real / manifest_path
    if not candidate.resolve(strict=False).is_relative_to(root_real):
        raise ValueError(f"Manifest path escapes repository root: {raw!r}")
    # Return unresolved candidate so os.open(..., O_NOFOLLOW) enforces the leaf atomically.
    return candidate


def _read_manifest_text(manifest_path: Path) -> str | None:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(manifest_path, flags)
    except FileNotFoundError:
        return None
    except IsADirectoryError as exc:
        raise ValueError(f"Manifest path is a directory: {manifest_path}") from exc
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.EISDIR):
            raise ValueError(f"Unsafe manifest path {manifest_path}: {exc}") from exc
        raise

    chunks: list[bytes] = []
    total = 0
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Manifest path must be a regular file: {manifest_path}")
        if st.st_size > MAX_MANIFEST_BYTES:
            raise ValueError(f"Manifest exceeds maximum size of {MAX_MANIFEST_BYTES} bytes: {manifest_path}")
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            while total <= MAX_MANIFEST_BYTES:
                chunk = handle.read(min(_READ_CHUNK_BYTES, MAX_MANIFEST_BYTES + 1 - total))
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
    finally:
        if fd >= 0:
            os.close(fd)

    if total > MAX_MANIFEST_BYTES:
        raise ValueError(f"Manifest exceeds maximum size of {MAX_MANIFEST_BYTES} bytes: {manifest_path}")

    try:
        return b"".join(chunks).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Manifest is not valid UTF-8: {manifest_path}") from exc


def render_release_notes(
    tag: str,
    manifest_path: Path,
    *,
    repo_root: Path | None = None,
) -> dict[str, object] | None:
    clean_tag = validate_tag(tag)
    safe_path = _validate_manifest_path(manifest_path, repo_root=repo_root)
    raw_text = _read_manifest_text(safe_path)
    if raw_text is None:
        return None

    data = json.loads(raw_text)
    if not isinstance(data, dict):
        raise ValueError("version.json root must be a JSON object")

    target_version = clean_tag.removeprefix("v")
    releases = data.get("releases")
    if not isinstance(releases, list):
        return None

    matched: dict[str, object] | None = None
    for entry in releases:
        if not isinstance(entry, dict):
            continue
        entry_version = str(entry.get("version") or "").strip().removeprefix("v")
        if entry_version == target_version:
            matched = entry
            break

    if matched is None:
        return None

    entry_title = str(matched.get("title") or "").strip()
    title = f"{clean_tag} — {entry_title}" if entry_title else clean_tag
    body = _render_markdown(matched)

    return {
        "tag": clean_tag,
        "version": target_version,
        "title": title,
        "body": body,
        "prerelease": is_prerelease(clean_tag),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render GitHub Release notes from version.json")
    parser.add_argument("--tag", required=True, help="Git tag name (e.g. v0.4.0)")
    parser.add_argument("--manifest", default="version.json", help="Path to version.json manifest")
    parser.add_argument(
        "--repo-root",
        help="Optional repository root to enforce safe relative manifest paths",
    )
    parser.add_argument("--title-out", help="File path to write release title")
    parser.add_argument("--notes-out", help="File path to write Markdown release notes")
    parser.add_argument("--meta-out", help="File path to write JSON metadata")
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    known_flags = {"-h", "--help", "--tag", "--manifest", "--repo-root", "--title-out", "--notes-out", "--meta-out"}
    normalized_argv: list[str] = []
    i = 0
    while i < len(raw_argv):
        tok = raw_argv[i]
        if tok == "--":
            normalized_argv.extend(raw_argv[i:])
            break
        if (
            tok == "--manifest"
            and i + 1 < len(raw_argv)
            and raw_argv[i + 1].startswith("-")
            and raw_argv[i + 1].split("=", 1)[0] not in known_flags
        ):
            normalized_argv.append(f"--manifest={raw_argv[i + 1]}")
            i += 2
            continue
        normalized_argv.append(tok)
        i += 1
    args = parser.parse_args(normalized_argv)

    try:
        result = render_release_notes(
            args.tag,
            Path(args.manifest),
            repo_root=Path(args.repo_root) if args.repo_root else None,
        )
    except (ValueError, json.JSONDecodeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if result is None:
        print(f"FALLBACK: no matching release entry for {args.tag} in {args.manifest}", file=sys.stderr)
        return FALLBACK_EXIT_CODE

    if args.title_out:
        Path(args.title_out).write_text(str(result["title"]), encoding="utf-8")
    if args.notes_out:
        Path(args.notes_out).write_text(str(result["body"]), encoding="utf-8")
    if args.meta_out:
        Path(args.meta_out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
