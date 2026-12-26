"""Falsifiable unit and workflow security tests for automated GitHub Releases."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER_DIR = REPO_ROOT / "runner"
if str(RUNNER_DIR) not in sys.path:
    sys.path.insert(0, str(RUNNER_DIR))

import render_release_notes  # noqa: E402


def _write_manifest(tmp_path: Path, payload: dict) -> Path:
    manifest = tmp_path / "version.json"
    manifest.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def test_render_full_manifest_entry_with_dict_changes(tmp_path: Path) -> None:
    manifest = _write_manifest(
        tmp_path,
        {
            "version": "0.4.0",
            "releases": [
                {
                    "version": "0.4.0",
                    "codename": "Full Audit Remediation",
                    "title": "Audit Remediation 138/138 & PG16 Constraints",
                    "description": "Hardening completo su backend, frontend e CI.",
                    "highlights": [
                        "Sicurezza fail-closed in produzione",
                        "Migrazioni Alembic 0050 e 0051",
                    ],
                    "changes": [
                        {
                            "category": "security",
                            "module": "backend/auth",
                            "text": "Validazione fail-closed SECRET_KEY >= 32 char.",
                        },
                        {
                            "category": "feat",
                            "module": "backend/alembic",
                            "text": "Vincoli univoci PG16 su invoices.",
                        },
                    ],
                    "breaking_changes": ["Richiede SECRET_KEY >= 32 char in produzione."],
                    "migration_notes": "Eseguire pg_dump preventivo prima di 0050/0051.",
                }
            ],
        },
    )

    result = render_release_notes.render_release_notes("v0.4.0", manifest)

    assert result is not None
    assert result["tag"] == "v0.4.0"
    assert result["version"] == "0.4.0"
    assert result["prerelease"] is False
    assert result["title"] == "v0.4.0 — Audit Remediation 138/138 & PG16 Constraints"
    body = str(result["body"])
    assert "> **Codename:** Full Audit Remediation" in body
    assert "Hardening completo su backend, frontend e CI." in body
    assert "## Highlights" in body
    assert "- Sicurezza fail-closed in produzione" in body
    assert "## Changes" in body
    assert "- **[security]** (`backend/auth`): Validazione fail-closed SECRET_KEY >= 32 char." in body
    assert "## Breaking Changes" in body
    assert "- Richiede SECRET_KEY >= 32 char in produzione." in body
    assert "## Migration Notes" in body
    assert "Eseguire pg_dump preventivo prima di 0050/0051." in body


def test_render_string_changes_omits_empty_sections(tmp_path: Path) -> None:
    manifest = _write_manifest(
        tmp_path,
        {
            "version": "1.2.0",
            "releases": [
                {
                    "version": "1.2.0",
                    "title": "",
                    "description": "Minor release",
                    "highlights": [],
                    "changes": ["Added reusable release workflow", "Updated docs"],
                    "breaking_changes": [],
                    "migration_notes": "",
                }
            ],
        },
    )

    result = render_release_notes.render_release_notes("v1.2.0", manifest)

    assert result is not None
    assert result["title"] == "v1.2.0"
    body = str(result["body"])
    assert "Minor release" in body
    assert "## Changes" in body
    assert "- Added reusable release workflow" in body
    assert "## Highlights" not in body
    assert "## Breaking Changes" not in body
    assert "## Migration Notes" not in body


def test_cli_fallback_exit_code_when_manifest_or_version_missing(tmp_path: Path) -> None:
    title_out = tmp_path / "title.txt"
    notes_out = tmp_path / "notes.md"
    meta_out = tmp_path / "meta.json"

    proc_missing_file = subprocess.run(
        [
            sys.executable,
            str(RUNNER_DIR / "render_release_notes.py"),
            "--tag",
            "v0.4.0",
            "--manifest",
            str(tmp_path / "nonexistent.json"),
            "--title-out",
            str(title_out),
            "--notes-out",
            str(notes_out),
            "--meta-out",
            str(meta_out),
        ],
        capture_output=True,
        text=True,
    )
    assert proc_missing_file.returncode == 3

    manifest = _write_manifest(tmp_path, {"version": "0.3.0", "releases": [{"version": "0.3.0"}]})
    proc_missing_ver = subprocess.run(
        [
            sys.executable,
            str(RUNNER_DIR / "render_release_notes.py"),
            "--tag",
            "v0.4.0",
            "--manifest",
            str(manifest),
            "--title-out",
            str(title_out),
            "--notes-out",
            str(notes_out),
            "--meta-out",
            str(meta_out),
        ],
        capture_output=True,
        text=True,
    )
    assert proc_missing_ver.returncode == 3


@pytest.mark.parametrize("bad_tag", ["", "0.4.0", "v1.0;rm -rf /", "../v1.0", "v1.0 $(id)", "v1 0"])
def test_invalid_tags_rejected(tmp_path: Path, bad_tag: str) -> None:
    with pytest.raises(ValueError):
        render_release_notes.validate_tag(bad_tag)

    proc = subprocess.run(
        [
            sys.executable,
            str(RUNNER_DIR / "render_release_notes.py"),
            "--tag",
            bad_tag,
            "--manifest",
            str(tmp_path / "version.json"),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1


def test_malformed_json_manifest_raises_and_cli_exits_1(tmp_path: Path) -> None:
    bad_manifest = tmp_path / "version.json"
    bad_manifest.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        render_release_notes.render_release_notes("v0.4.0", bad_manifest)

    proc = subprocess.run(
        [
            sys.executable,
            str(RUNNER_DIR / "render_release_notes.py"),
            "--tag",
            "v0.4.0",
            "--manifest",
            str(bad_manifest),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert proc.returncode not in (0, 3)
    assert "ERROR:" in proc.stderr


def test_double_v_prefix_does_not_match_spurious(tmp_path: Path) -> None:
    double_manifest = _write_manifest(
        tmp_path,
        {
            "version": "0.4.0",
            "releases": [
                {
                    "version": "vv0.4.0",
                    "title": "Spurious double prefix",
                }
            ],
        },
    )
    assert render_release_notes.render_release_notes("v0.4.0", double_manifest) is None

    single_dir = tmp_path / "single"
    single_dir.mkdir()
    single_manifest = _write_manifest(
        single_dir,
        {
            "version": "0.4.0",
            "releases": [
                {
                    "version": "v0.4.0",
                    "title": "Single prefix ok",
                }
            ],
        },
    )
    result = render_release_notes.render_release_notes("v0.4.0", single_manifest)
    assert result is not None
    assert result["version"] == "0.4.0"


def test_prerelease_detection() -> None:
    assert render_release_notes.is_prerelease("v0.5.0-rc.1") is True
    assert render_release_notes.is_prerelease("v1.0.0-alpha") is True
    assert render_release_notes.is_prerelease("v0.4.0") is False


def test_github_release_workflow_security_and_standard_ci_compat() -> None:
    rel_wf = REPO_ROOT / ".github" / "workflows" / "github-release.yml"
    assert rel_wf.is_file(), "github-release.yml must exist"
    rel_text = rel_wf.read_text(encoding="utf-8")

    assert "workflow_call:" in rel_text
    assert "runs-on: ubuntu-latest" in rel_text
    assert "timeout-minutes:" in rel_text
    assert "contents: write" in rel_text
    assert "--verify-tag" in rel_text
    assert "render_release_notes.py" in rel_text

    # Guard against script injection inside run: blocks
    run_blocks = re.findall(r"run:\s*\|\n((?:[ \t]+.*\n?)*)", rel_text)
    assert len(run_blocks) >= 2
    for block in run_blocks:
        assert "${{ inputs." not in block
        assert "${{ github." not in block

    # Backwards compatibility: standard-ci.yml MUST NOT request contents: write
    std_text = (REPO_ROOT / ".github" / "workflows" / "standard-ci.yml").read_text(encoding="utf-8")
    assert "contents: write" not in std_text

    assert "ref: refs/tags/${{ steps.target.outputs.tag }}" in rel_text
    assert rel_text.count("persist-credentials: false") >= 2
    assert '[[ "$MANIFEST_PATH" == -* ]]' in rel_text
