"""Portable smoke tests for the bundled CI runner modules."""

from __future__ import annotations

from pathlib import Path
import sys

RUNNER_DIR = Path(__file__).resolve().parents[1] / "runner"
if str(RUNNER_DIR) not in sys.path:
    sys.path.insert(0, str(RUNNER_DIR))

import check_portability  # noqa: E402
import detect_stacks  # noqa: E402
import test_runner  # noqa: E402


def test_detect_stacks_identifies_python_node_and_docker(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'sample'\n", encoding="utf-8")
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_sample.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    (tmp_path / "package.json").write_text('{"scripts": {"build": "echo ok"}}\n', encoding="utf-8")
    (tmp_path / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")

    info = detect_stacks.detect_stacks(tmp_path)

    assert set(info["stacks"]) >= {"python", "node", "docker"}
    assert info["python"]["manifest"] == "pyproject.toml"
    assert info["node"][0]["has_build"] is True
    assert info["docker"] == ["Dockerfile"]


def test_check_portability_flags_hardcoded_host_paths(tmp_path: Path) -> None:
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    bad_path = "/" + "home" + "/alice/project/data.json"
    (tests_dir / "test_bad.py").write_text(f"DATA = {bad_path!r}\n", encoding="utf-8")
    (tests_dir / "test_clean.py").write_text("DATA = 'relative/data.json'\n", encoding="utf-8")

    findings = check_portability.scan_portability(tmp_path)

    assert len(findings) == 1
    assert findings[0]["file"] == "tests/test_bad.py"
    assert findings[0]["rule"] == "HARDCODED_HOME_PATH"


def test_partition_modules_for_shard_splits_deterministically() -> None:
    modules = ["tests/test_a.py", "tests/test_b.py", "tests/test_c.py", "tests/test_d.py"]

    shard_1 = test_runner.partition_modules_for_shard(modules, 1, 2)
    shard_2 = test_runner.partition_modules_for_shard(modules, 2, 2)

    assert shard_1 == ["tests/test_a.py", "tests/test_c.py"]
    assert shard_2 == ["tests/test_b.py", "tests/test_d.py"]
    assert sorted(shard_1 + shard_2) == sorted(modules)
