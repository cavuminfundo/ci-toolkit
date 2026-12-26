"""Falsifiable unit and workflow security tests for automated GitHub Releases."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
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


def _extract_run_blocks_stdlib(yaml_text: str) -> list[str]:
    """Extract literal `run: |[-+]?` block bodies while preserving internal blank lines."""
    blocks: list[str] = []
    lines = yaml_text.splitlines()
    i = 0
    while i < len(lines):
        match = re.match(r"^([ \t]*)run:\s*\|[-+]?\s*$", lines[i])
        if not match:
            i += 1
            continue
        key_indent = len(match.group(1))
        i += 1
        body_lines: list[str] = []
        block_indent: int | None = None
        while i < len(lines):
            line = lines[i]
            if line.strip() == "":
                body_lines.append("")
                i += 1
                continue
            line_indent = len(line) - len(line.lstrip(" \t"))
            if block_indent is None:
                if line_indent <= key_indent:
                    break
                block_indent = line_indent
            elif line_indent < block_indent:
                break
            body_lines.append(line[block_indent:])
            i += 1
        while body_lines and body_lines[-1] == "":
            body_lines.pop()
        blocks.append("\n".join(body_lines) + ("\n" if body_lines else ""))
    return blocks


def _extract_checkout_step_blocks(yaml_text: str) -> list[str]:
    """Extract each `- uses: actions/checkout@...` step block until the next peer or parent line."""
    blocks: list[str] = []
    lines = yaml_text.splitlines()
    i = 0
    while i < len(lines):
        match = re.match(r"^([ \t]*)-\s+uses:\s*actions/checkout@", lines[i])
        if not match:
            i += 1
            continue
        step_indent = len(match.group(1))
        step_lines = [lines[i]]
        i += 1
        while i < len(lines):
            line = lines[i]
            if line.strip() == "":
                step_lines.append(line)
                i += 1
                continue
            line_indent = len(line) - len(line.lstrip(" \t"))
            if line_indent <= step_indent:
                break
            step_lines.append(line)
            i += 1
        while step_lines and step_lines[-1].strip() == "":
            step_lines.pop()
        blocks.append("\n".join(step_lines))
    return blocks


def test_github_release_workflow_full_run_blocks_and_structural_checkout_hardening() -> None:
    rel_text = (REPO_ROOT / ".github" / "workflows" / "github-release.yml").read_text(encoding="utf-8")

    blocks = _extract_run_blocks_stdlib(rel_text)
    assert len(blocks) == 2
    assert "render_release_notes.py" in blocks[1]
    assert "gh release create" in blocks[1]
    for block in blocks:
        assert "${{" not in block

    checkouts = _extract_checkout_step_blocks(rel_text)
    assert len(checkouts) >= 2
    for step_block in checkouts:
        assert "persist-credentials: false" in step_block

    for expected in (
        "toolkit_checkout_ref",
        "refs/tags/$TOOLKIT_REF",
        "trap 'rm -f --",
        '--repo-root "$PWD"',
        'grep -qi "release not found"',
    ):
        assert expected in rel_text

    not_found_idx = blocks[1].find("release not found")
    edit_idx = blocks[1].find("gh release edit")
    extra_flags_idx = blocks[1].find("EXTRA_FLAGS=()")
    assert not_found_idx != -1
    assert edit_idx != -1
    assert extra_flags_idx != -1
    assert extra_flags_idx > not_found_idx
    assert extra_flags_idx > edit_idx


def test_double_v_prefix_symmetric_on_tag_and_manifest(tmp_path: Path) -> None:
    manifest = _write_manifest(
        tmp_path,
        {
            "version": "0.4.0",
            "releases": [{"version": "0.4.0"}, {"version": "v0.4.0"}],
        },
    )
    assert render_release_notes.render_release_notes("vv0.4.0", manifest) is None


def test_manifest_size_boundary_symlink_nonregular_and_traversal(tmp_path: Path) -> None:
    limit = render_release_notes.MAX_MANIFEST_BYTES
    assert limit == 5 * 1024 * 1024

    base_payload = {"version": "0.4.0", "releases": [{"version": "0.4.0", "description": ""}]}
    base_bytes = json.dumps(base_payload, separators=(",", ":")).encode("utf-8")
    pad = limit - len(base_bytes)
    assert pad > 0

    exact_bytes = json.dumps(
        {"version": "0.4.0", "releases": [{"version": "0.4.0", "description": "a" * pad}]},
        separators=(",", ":"),
    ).encode("utf-8")
    assert len(exact_bytes) == limit
    exact_manifest = tmp_path / "exact.json"
    exact_manifest.write_bytes(exact_bytes)
    result = render_release_notes.render_release_notes("v0.4.0", exact_manifest)
    assert result is not None
    assert result["version"] == "0.4.0"

    big_bytes = json.dumps(
        {"version": "0.4.0", "releases": [{"version": "0.4.0", "description": "a" * (pad + 1)}]},
        separators=(",", ":"),
    ).encode("utf-8")
    assert len(big_bytes) == limit + 1
    big_manifest = tmp_path / "big.json"
    big_manifest.write_bytes(big_bytes)
    with pytest.raises(ValueError):
        render_release_notes.render_release_notes("v0.4.0", big_manifest)
    proc_big = subprocess.run(
        [
            sys.executable,
            str(RUNNER_DIR / "render_release_notes.py"),
            "--tag",
            "v0.4.0",
            "--manifest",
            str(big_manifest),
        ],
        capture_output=True,
        text=True,
    )
    assert proc_big.returncode == 1

    real_manifest = tmp_path / "real.json"
    real_manifest.write_text(
        json.dumps({"version": "0.4.0", "releases": [{"version": "0.4.0"}]}),
        encoding="utf-8",
    )
    link = tmp_path / "version.json"
    link.symlink_to(real_manifest)
    with pytest.raises(ValueError):
        render_release_notes.render_release_notes("v0.4.0", link)
    with pytest.raises(ValueError):
        render_release_notes.render_release_notes("v0.4.0", Path("version.json"), repo_root=tmp_path)
    proc_link = subprocess.run(
        [
            sys.executable,
            str(RUNNER_DIR / "render_release_notes.py"),
            "--tag",
            "v0.4.0",
            "--manifest",
            "version.json",
            "--repo-root",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
    )
    assert proc_link.returncode == 1

    directory = tmp_path / "dir.json"
    directory.mkdir()
    with pytest.raises(ValueError):
        render_release_notes.render_release_notes("v0.4.0", directory)
    proc_dir = subprocess.run(
        [
            sys.executable,
            str(RUNNER_DIR / "render_release_notes.py"),
            "--tag",
            "v0.4.0",
            "--manifest",
            str(directory),
        ],
        capture_output=True,
        text=True,
    )
    assert proc_dir.returncode == 1

    if hasattr(os, "mkfifo"):
        fifo = tmp_path / "pipe.json"
        os.mkfifo(fifo)
        with pytest.raises(ValueError):
            render_release_notes.render_release_notes("v0.4.0", fifo)
        proc_fifo = subprocess.run(
            [
                sys.executable,
                str(RUNNER_DIR / "render_release_notes.py"),
                "--tag",
                "v0.4.0",
                "--manifest",
                str(fifo),
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        assert proc_fifo.returncode == 1

    # Use a regular file here so symlink rejection cannot mask a missing `..` check.
    trav_dir = tmp_path / "trav"
    (trav_dir / "sub").mkdir(parents=True)
    _write_manifest(trav_dir, {"version": "0.4.0", "releases": [{"version": "0.4.0"}]})
    traversal = Path(trav_dir / "sub" / ".." / "version.json")
    with pytest.raises(ValueError):
        render_release_notes.render_release_notes("v0.4.0", traversal)
    proc_trav = subprocess.run(
        [
            sys.executable,
            str(RUNNER_DIR / "render_release_notes.py"),
            "--tag",
            "v0.4.0",
            "--manifest",
            str(traversal),
        ],
        capture_output=True,
        text=True,
    )
    assert proc_trav.returncode == 1

    missing = tmp_path / "missing.json"
    assert render_release_notes.render_release_notes("v0.4.0", missing) is None
    proc_missing = subprocess.run(
        [
            sys.executable,
            str(RUNNER_DIR / "render_release_notes.py"),
            "--tag",
            "v0.4.0",
            "--manifest",
            str(missing),
        ],
        capture_output=True,
        text=True,
    )
    assert proc_missing.returncode == 3


def test_cli_repo_root_enforces_relative_safe_manifest(tmp_path: Path) -> None:
    root_manifest = _write_manifest(
        tmp_path,
        {"version": "0.4.0", "releases": [{"version": "0.4.0", "title": "Root"}]},
    )
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir()
    _write_manifest(
        meta_dir,
        {"version": "0.4.0", "releases": [{"version": "0.4.0", "title": "Meta"}]},
    )
    (tmp_path / "symdir").symlink_to(meta_dir)

    script = str(RUNNER_DIR / "render_release_notes.py")
    # Keep cwd at REPO_ROOT so relative lookups only succeed if --repo-root is honored.
    for valid_rel in ("version.json", "meta/version.json"):
        proc = subprocess.run(
            [
                sys.executable,
                script,
                "--tag",
                "v0.4.0",
                "--manifest",
                valid_rel,
                "--repo-root",
                str(tmp_path),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"expected rc=0 for {valid_rel!r}, got {proc.returncode}: {proc.stderr}"

    for bad_manifest in (
        str(root_manifest),
        "-evil.json",
        "../escape.json",
        "./",
        ".",
        "bad;name.json",
        "symdir/version.json",
    ):
        proc = subprocess.run(
            [
                sys.executable,
                script,
                "--tag",
                "v0.4.0",
                "--manifest",
                bad_manifest,
                "--repo-root",
                str(tmp_path),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 1, f"expected rc=1 for {bad_manifest!r}, got {proc.returncode}: {proc.stderr}"

    proc_abs_no_root = subprocess.run(
        [sys.executable, script, "--tag", "v0.4.0", "--manifest", str(root_manifest)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc_abs_no_root.returncode == 0


def test_github_release_bash_blocks_execution_real(tmp_path: Path) -> None:
    rel_text = (REPO_ROOT / ".github" / "workflows" / "github-release.yml").read_text(encoding="utf-8")
    blocks = _extract_run_blocks_stdlib(rel_text)
    assert len(blocks) == 2

    def _run_block1(case_name: str, extra_env: dict[str, str]) -> tuple[subprocess.CompletedProcess[str], str]:
        gh_out = tmp_path / f"github_output_{case_name}.txt"
        gh_out.write_text("", encoding="utf-8")
        env = {
            "PATH": "/usr/bin:/bin",
            "GITHUB_OUTPUT": str(gh_out),
            "REF_NAME": "",
            **extra_env,
        }
        proc = subprocess.run(["bash", "-c", blocks[0]], env=env, capture_output=True, text=True)
        return proc, gh_out.read_text(encoding="utf-8")

    proc_tag, out_tag = _run_block1(
        "tag",
        {"INPUT_TAG": "v1.1.2", "INPUT_TOOLKIT_REF": "v1.1.2", "INPUT_MANIFEST_PATH": "version.json"},
    )
    assert proc_tag.returncode == 0, proc_tag.stderr
    assert "toolkit_checkout_ref=refs/tags/v1.1.2" in out_tag.splitlines()
    assert "toolkit_ref=v1.1.2" in out_tag.splitlines()

    sha = "a" * 40
    proc_sha, out_sha = _run_block1(
        "sha",
        {"INPUT_TAG": "v1.1.2", "INPUT_TOOLKIT_REF": sha, "INPUT_MANIFEST_PATH": "version.json"},
    )
    assert proc_sha.returncode == 0, proc_sha.stderr
    assert f"toolkit_checkout_ref={sha}" in out_sha.splitlines()

    proc_flag, _ = _run_block1(
        "flag",
        {"INPUT_TAG": "v1.1.2", "INPUT_TOOLKIT_REF": "v1.1.2", "INPUT_MANIFEST_PATH": "-flag"},
    )
    assert proc_flag.returncode == 1

    tmp_work = tmp_path / "work"
    (tmp_work / ".ci-toolkit" / "runner").mkdir(parents=True)
    shutil.copy2(
        RUNNER_DIR / "render_release_notes.py",
        tmp_work / ".ci-toolkit" / "runner" / "render_release_notes.py",
    )
    _write_manifest(
        tmp_work,
        {
            "version": "0.4.0-rc.1",
            "releases": [{"version": "0.4.0-rc.1", "title": "RC 1", "description": "Release candidate"}],
        },
    )
    tmp_runner = tmp_path / "runner_temp"
    tmp_runner.mkdir()
    tmp_bin = tmp_path / "bin"
    tmp_bin.mkdir()
    gh_shim = tmp_bin / "gh"
    gh_shim.write_text(
        "#!/usr/bin/env bash\n"
        'printf "%s\\n" "$*" >> "$MOCK_GH_LOG"\n'
        'if [ "${1:-}" = "release" ] && [ "${2:-}" = "view" ]; then\n'
        '  if [ -n "${MOCK_VIEW_STDERR:-}" ]; then\n'
        '    printf "%s\\n" "$MOCK_VIEW_STDERR" >&2\n'
        "  fi\n"
        '  exit "${MOCK_VIEW_RC:-0}"\n'
        "fi\n"
        "exit 0\n",
        encoding="utf-8",
    )
    gh_shim.chmod(0o755)

    path_env = os.pathsep.join([str(tmp_bin), str(Path(sys.executable).parent), "/usr/bin", "/bin"])
    temp_files = ("release-title.txt", "release-notes.md", "release-meta.json", "gh-release-view.err")

    def _run_block2(
        case_name: str, view_rc: str, view_stderr: str
    ) -> tuple[subprocess.CompletedProcess[str], list[str]]:
        log_file = tmp_path / f"gh_{case_name}.log"
        log_file.write_text("", encoding="utf-8")
        env = {
            "PATH": path_env,
            "RUNNER_TEMP": str(tmp_runner),
            "GH_TOKEN": "stub",
            "RELEASE_TAG": "v0.4.0-rc.1",
            "MANIFEST_PATH": "version.json",
            "MOCK_GH_LOG": str(log_file),
            "MOCK_VIEW_RC": view_rc,
            "MOCK_VIEW_STDERR": view_stderr,
        }
        proc = subprocess.run(["bash", "-c", blocks[1]], cwd=tmp_work, env=env, capture_output=True, text=True)
        return proc, log_file.read_text(encoding="utf-8").splitlines()

    proc_create, log_create = _run_block2("create", "1", "release not found")
    assert proc_create.returncode == 0, proc_create.stderr
    create_lines = [line for line in log_create if line.startswith("release create ")]
    assert len(create_lines) == 1
    assert "--prerelease" in create_lines[0].split()
    for name in temp_files:
        assert not (tmp_runner / name).exists(), f"{name} was not cleaned up by trap"

    proc_403, log_403 = _run_block2("403", "1", "HTTP 403: API rate limit exceeded")
    assert proc_403.returncode != 0
    assert not any(line.startswith("release create ") for line in log_403)
    for name in temp_files:
        assert not (tmp_runner / name).exists(), f"{name} was not cleaned up by trap"

    proc_empty, log_empty = _run_block2("empty_err", "1", "")
    assert proc_empty.returncode != 0
    assert proc_empty.stderr.strip() != ""
    assert not any(line.startswith("release create ") for line in log_empty)

    proc_edit, log_edit = _run_block2("edit", "0", "")
    assert proc_edit.returncode == 0, proc_edit.stderr
    edit_lines = [line for line in log_edit if line.startswith("release edit ")]
    assert len(edit_lines) == 1
    assert "--prerelease" not in edit_lines[0].split()
    for name in temp_files:
        assert not (tmp_runner / name).exists(), f"{name} was not cleaned up by trap"
