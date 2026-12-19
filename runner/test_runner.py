#!/usr/bin/env python3
"""Stdlib-only cross-workspace FIFO test semaphore, hardware auto-tuner, and parallel pytest orchestrator."""

from __future__ import annotations

import concurrent.futures
import configparser
import contextlib
from dataclasses import asdict, dataclass, field
import errno
import fcntl
import fnmatch
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from typing import Iterator

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

ANTIGRAVITY_TEST_QUEUE_DIR_ENV = "ANTIGRAVITY_TEST_QUEUE_DIR"
ANTIGRAVITY_TEST_LOCK_HELD_ENV = "ANTIGRAVITY_TEST_LOCK_HELD"
ANTIGRAVITY_TEST_QUEUE_TIMEOUT_ENV = "ANTIGRAVITY_TEST_QUEUE_TIMEOUT_S"

DEFAULT_QUEUE_TIMEOUT_S = 2700.0
_MAX_CONFIG_BYTES = 65536
_POLL_INTERVAL_S = 0.05
_QUEUE_LOG_INTERVAL_S = 15.0
_DEAD_HOLDER_WARN_S = 5.0
_POOL_GRACE_TIMEOUT_S = 1.5

THREAD_CAP_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)
_ALLOWED_SOLVER_EXACT = frozenset({
    "ORT_NUM_THREADS",
    "RAYON_NUM_THREADS",
})
_SOLVER_SEARCH_WORKERS_RE = re.compile(r"^[A-Z][A-Z0-9_]*_NUM_SEARCH_WORKERS$")
ALLOWED_SOLVER_ENV_VARS = _ALLOWED_SOLVER_EXACT


def is_allowed_solver_env_var(name: str) -> bool:
    return isinstance(name, str) and (
        name in _ALLOWED_SOLVER_EXACT or bool(_SOLVER_SEARCH_WORKERS_RE.fullmatch(name))
    )


_SECRET_ENV_SUBSTRINGS = (
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "KEY",
    "CREDENTIAL",
    "AUTH",
    "COOKIE",
    "SESSION",
)
_HIJACK_ENV_EXACT = frozenset({
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "PYTHONPATH",
    "PYTHONSTARTUP",
    "PATH",
    "BASH_ENV",
    "ENV",
})
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_MAX_PRE_CHECKS = 10
_PRE_CHECK_TIMEOUT_S = 60.0
_ALLOWED_CONFIG_KEYS = frozenset({
    "parallel",
    "max_workers",
    "min_workers",
    "threads_per_worker",
    "worker_mem_mb",
    "solver_workers_cap",
    "solver_env_var",
    "module_timeout_s",
    "per_test_dump_timeout_s",
    "durations",
    "isolate_test_database_url",
    "serial_modules",
    "ignore_globs",
    "env",
    "pre_checks",
    "fast_globs",
})
_TICKET_RE = re.compile(r"^ticket_(\d+)_(\d+)\.lock$")
_IGNORED_DISCOVERY_DIRS = frozenset({
    ".venv",
    "venv",
    "node_modules",
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "dist",
    "build",
})
_UV_RUN_VAL_FLAGS = frozenset({
    "--with",
    "--with-editable",
    "--with-requirements",
    "--python",
    "-p",
    "--project",
    "--directory",
    "-C",
    "--from",
    "--extra",
    "--group",
    "--env-file",
    "--index",
    "--default-index",
    "--index-url",
    "--extra-index-url",
    "--find-links",
    "--prerelease",
    "--resolution",
    "--index-strategy",
    "--keyring-provider",
    "--config-setting",
    "--package",
})
_PYTEST_VAL_FLAGS = frozenset({
    "-k",
    "-m",
    "-o",
    "-c",
    "--rootdir",
    "--maxfail",
    "-W",
    "--tb",
    "--durations",
    "--durations-min",
    "--ignore",
    "--ignore-glob",
    "--deselect",
    "-p",
    "-r",
    "--capture",
    "--color",
    "--log-level",
    "--log-format",
    "--log-date-format",
    "--log-cli-level",
    "--log-cli-format",
    "--log-cli-date-format",
    "--verbosity",
    "--show-capture",
    "--assert",
    "--junit-prefix",
    "--confcutdir",
    "--import-mode",
    "--pastebin",
    "--basetemp",
    "--junitxml",
    "--log-file",
    "--cov",
    "--cov-report",
    "--cov-config",
    "-n",
    "--numprocesses",
    "--dist",
    "--tx",
})
_INCOMPATIBLE_PYTEST_EXACT = frozenset({
    "--collect-only",
    "--co",
    "--pdb",
    "--trace",
    "--version",
    "-V",
    "--help",
    "-h",
    "--basetemp",
    "--junitxml",
    "--log-file",
    "-n",
    "--numprocesses",
})
_INCOMPATIBLE_PYTEST_PREFIXES = (
    "--basetemp=",
    "--junitxml=",
    "--log-file=",
    "--numprocesses=",
)


class QueueSecurityError(RuntimeError):
    """Raised when queue_dir or lock files fail anti-symlink/ownership validation."""


class QueueTimeoutError(TimeoutError):
    """Raised when waiting in the cross-workspace test queue exceeds queue_timeout_s."""


class RunnerConfigError(ValueError):
    """Raised when .agents/test_runner.json violates schema or symlink security checks."""


@dataclass(frozen=True)
class QueueAcquisition:
    acquired: bool
    reentrant: bool
    queue_wait_s: float
    lock_path: str
    error: str | None = None


@dataclass(frozen=True)
class RunnerConfig:
    parallel: bool = True
    max_workers: int | None = None
    min_workers: int = 1
    threads_per_worker: int = 1
    worker_mem_mb: int = 384
    solver_workers_cap: int | None = None
    solver_env_var: str | None = None
    module_timeout_s: float = 180.0
    per_test_dump_timeout_s: float = 60.0
    durations: int = 5
    isolate_test_database_url: bool = False
    serial_modules: tuple[str, ...] = ()
    ignore_globs: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    pre_checks: tuple[tuple[str, ...], ...] = ()
    fast_globs: tuple[str, ...] = ()


@dataclass(frozen=True)
class NodeHardware:
    cpu_count: int
    total_mem_mb: int
    avail_mem_mb: int
    load_1m: float


@dataclass(frozen=True)
class AutoTunePlan:
    workers: int
    threads_per_worker: int
    thread_env: dict[str, str]
    parallel_extra_env: dict[str, str]
    hardware: NodeHardware
    config: RunnerConfig


@dataclass(frozen=True)
class PytestCommandSpec:
    runner_kind: str
    uv_exe: str | None
    uv_opts: tuple[str, ...]
    pytest_prefix: tuple[str, ...]
    pytest_flags: tuple[str, ...]
    target_args: tuple[str, ...]
    ignore_args: tuple[str, ...]
    ignore_globs: tuple[str, ...]
    has_filter: bool
    has_no_cacheprovider: bool
    has_durations: bool
    has_faulthandler_timeout: bool
    maxfail: int | None


def _resolve_queue_dir(queue_dir: str | Path | None = None) -> Path:
    if queue_dir is not None and str(queue_dir).strip():
        return Path(os.fspath(queue_dir))
    env_dir = os.environ.get(ANTIGRAVITY_TEST_QUEUE_DIR_ENV, "").strip()
    if env_dir:
        return Path(env_dir)
    uid = os.getuid()
    if os.path.isdir("/tmp") and os.access("/tmp", os.W_OK | os.X_OK):
        return Path(f"/tmp/antigravity_test_queue_{uid}")
    return Path(tempfile.gettempdir()) / f"antigravity_test_queue_{uid}"


def _ensure_secure_dir(path: Path) -> int:
    uid = os.getuid()
    try:
        st = os.lstat(path)
        if stat.S_ISLNK(st.st_mode):
            raise QueueSecurityError(f"Symlink queue_dir rejected: {path}")
    except FileNotFoundError:
        try:
            os.makedirs(path.parent, mode=0o700, exist_ok=True)
            os.mkdir(path, 0o700)
        except FileExistsError:
            pass
        except OSError as exc:
            raise QueueSecurityError(f"Failed creating queue_dir '{path}': {exc}") from exc
    except OSError as exc:
        raise QueueSecurityError(f"Failed inspecting queue_dir '{path}': {exc}") from exc

    try:
        dir_fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError as exc:
        raise QueueSecurityError(f"Unsafe queue_dir '{path}': {exc}") from exc

    try:
        os.set_inheritable(dir_fd, False)
        st_fd = os.fstat(dir_fd)
        if not stat.S_ISDIR(st_fd.st_mode):
            raise QueueSecurityError(f"queue_dir is not a directory: {path}")
        if st_fd.st_uid != uid:
            raise QueueSecurityError(f"Untrusted queue_dir owner uid={st_fd.st_uid}: {path}")
        if (st_fd.st_mode & 0o077) != 0:
            raise QueueSecurityError(
                f"Insecure queue_dir permissions {oct(stat.S_IMODE(st_fd.st_mode))}: {path}"
            )
    except BaseException:
        os.close(dir_fd)
        raise
    return dir_fd


def _open_secure_file(dir_fd: int, name: str, flags: int, mode: int = 0o600) -> int:
    uid = os.getuid()
    try:
        fd = os.open(name, flags | os.O_NOFOLLOW | os.O_CLOEXEC, mode, dir_fd=dir_fd)
    except (FileNotFoundError, FileExistsError):
        raise
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise QueueSecurityError(f"Symlink file rejected in queue_dir: {name}") from exc
        raise QueueSecurityError(f"Failed opening '{name}' securely: {exc}") from exc

    try:
        os.set_inheritable(fd, False)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise QueueSecurityError(f"Non-regular file rejected in queue_dir: {name}")
        if st.st_uid != uid:
            raise QueueSecurityError(f"Untrusted file owner uid={st.st_uid} on '{name}'")
    except BaseException:
        os.close(fd)
        raise
    return fd


def _read_suite_holder(dir_fd: int) -> dict[str, object]:
    fallback: dict[str, object] = {"repo": "unknown", "pid": None, "started_epoch": None, "cmd": ""}
    try:
        fd = _open_secure_file(dir_fd, "suite.lock", os.O_RDONLY)
    except FileNotFoundError:
        return fallback
    except OSError:
        return fallback

    try:
        chunks: list[bytes] = []
        remaining = 16384
        while remaining > 0:
            part = os.read(fd, remaining)
            if not part:
                break
            chunks.append(part)
            remaining -= len(part)
        raw = b"".join(chunks).decode("utf-8", errors="replace").strip()
        if not raw:
            return fallback
        data = json.loads(raw)
        if not isinstance(data, dict):
            return fallback
        return data
    except (OSError, ValueError):
        return fallback
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _allocate_ticket(dir_fd: int, repo_name: str) -> tuple[int, str, int]:
    meta_fd = _open_secure_file(dir_fd, "queue_meta.lock", os.O_RDWR | os.O_CREAT, mode=0o600)
    try:
        fcntl.flock(meta_fd, fcntl.LOCK_EX)
        seq_val = 0
        try:
            seq_fd = _open_secure_file(dir_fd, "seq.txt", os.O_RDONLY)
        except FileNotFoundError:
            seq_fd = None
        if seq_fd is not None:
            try:
                raw_seq = os.read(seq_fd, 64).decode("utf-8", errors="replace").strip()
                if raw_seq.isdigit():
                    seq_val = int(raw_seq)
            except OSError:
                pass
            finally:
                os.close(seq_fd)

        max_existing = 0
        for entry in os.listdir(dir_fd):
            m = _TICKET_RE.match(entry)
            if m:
                max_existing = max(max_existing, int(m.group(1)))

        my_seq = max(seq_val, max_existing) + 1
        seq_out_fd = _open_secure_file(
            dir_fd,
            "seq.txt",
            os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
            mode=0o600,
        )
        try:
            os.write(seq_out_fd, f"{my_seq}\n".encode("utf-8"))
        finally:
            os.close(seq_out_fd)

        pid = os.getpid()
        ticket_name = f"ticket_{my_seq:010d}_{pid}.lock"
        ticket_fd = _open_secure_file(
            dir_fd,
            ticket_name,
            os.O_CREAT | os.O_EXCL | os.O_RDWR,
            mode=0o600,
        )
        try:
            fcntl.flock(ticket_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            payload = json.dumps({"seq": my_seq, "pid": pid, "repo": repo_name})
            os.write(ticket_fd, payload.encode("utf-8"))
        except BaseException:
            try:
                os.unlink(ticket_name, dir_fd=dir_fd)
            except OSError:
                pass
            os.close(ticket_fd)
            raise
        return my_seq, ticket_name, ticket_fd
    finally:
        try:
            fcntl.flock(meta_fd, fcntl.LOCK_UN)
        except OSError:
            pass
        os.close(meta_fd)


def _scan_tickets_ahead(dir_fd: int, my_seq: int) -> int:
    earlier: list[tuple[int, int, str]] = []
    for entry in os.listdir(dir_fd):
        m = _TICKET_RE.match(entry)
        if not m:
            continue
        t_seq = int(m.group(1))
        t_pid = int(m.group(2))
        if t_seq < my_seq:
            earlier.append((t_seq, t_pid, entry))
    earlier.sort()

    ahead = 0
    for _, _, t_name in earlier:
        try:
            t_fd = _open_secure_file(dir_fd, t_name, os.O_RDWR)
        except FileNotFoundError:
            continue
        try:
            try:
                fcntl.flock(t_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                ahead += 1
                continue
            except OSError as exc:
                if exc.errno in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                    ahead += 1
                    continue
                raise
            # Ticket unlocked: verify inode matches before removing orphan left by crashed waiter.
            try:
                fd_ino = os.fstat(t_fd).st_ino
                path_st = os.lstat(t_name, dir_fd=dir_fd)
                if stat.S_ISREG(path_st.st_mode) and path_st.st_ino == fd_ino:
                    os.unlink(t_name, dir_fd=dir_fd)
            except FileNotFoundError:
                pass
            finally:
                try:
                    fcntl.flock(t_fd, fcntl.LOCK_UN)
                except OSError:
                    pass
        finally:
            os.close(t_fd)
    return ahead


def _resolve_queue_timeout(queue_timeout_s: float | None) -> float:
    if queue_timeout_s is not None:
        return max(0.01, float(queue_timeout_s))
    raw = os.environ.get(ANTIGRAVITY_TEST_QUEUE_TIMEOUT_ENV, "").strip()
    if raw:
        try:
            val = float(raw)
            if math.isfinite(val) and val > 0:
                return val
        except ValueError:
            pass
    return DEFAULT_QUEUE_TIMEOUT_S


@contextlib.contextmanager
def acquire_test_queue_lock(
    repo_name: str,
    repo_root: str,
    cmd: str = "",
    queue_dir: str | Path | None = None,
    queue_timeout_s: float | None = None,
    caller_lock_held: str | None = None,
) -> Iterator[QueueAcquisition]:
    """Acquire exclusive cross-workspace FIFO lock on suite.lock with anti-symlink and orphan recovery."""
    q_dir = _resolve_queue_dir(queue_dir)
    # Validate queue_dir and suite.lock BEFORE checking reentrancy so symlinks never bypass security checks.
    dir_fd = _ensure_secure_dir(q_dir)
    suite_fd: int | None = None
    ticket_fd: int | None = None
    own_ticket_name: str | None = None
    suite_locked = False
    prev_lock_held: str | None = None
    env_modified = False

    try:
        suite_fd = _open_secure_file(dir_fd, "suite.lock", os.O_RDWR | os.O_CREAT, mode=0o600)
        lock_realpath = os.path.realpath(q_dir / "suite.lock")

        held_val = caller_lock_held or os.environ.get(ANTIGRAVITY_TEST_LOCK_HELD_ENV) or ""
        if held_val and held_val == lock_realpath:
            os.close(suite_fd)
            suite_fd = None
            os.close(dir_fd)
            dir_fd = -1
            prev_lock_held = os.environ.get(ANTIGRAVITY_TEST_LOCK_HELD_ENV)
            if prev_lock_held != lock_realpath:
                os.environ[ANTIGRAVITY_TEST_LOCK_HELD_ENV] = lock_realpath
                env_modified = True
            yield QueueAcquisition(
                acquired=True,
                reentrant=True,
                queue_wait_s=0.0,
                lock_path=lock_realpath,
                error=None,
            )
            return

        eff_timeout = _resolve_queue_timeout(queue_timeout_s)
        my_seq, own_ticket_name, ticket_fd = _allocate_ticket(dir_fd, repo_name)

        t_wait_start = time.monotonic()
        last_log_t = -1e9
        dead_holder_since: float | None = None
        dead_holder_warned = False

        while True:
            ahead = _scan_tickets_ahead(dir_fd, my_seq)
            if ahead == 0:
                try:
                    fcntl.flock(suite_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    suite_locked = True
                    break
                except BlockingIOError:
                    pass
                except OSError as exc:
                    if exc.errno not in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                        raise QueueSecurityError(f"Failed locking suite.lock: {exc}") from exc

            now = time.monotonic()
            wait_elapsed = now - t_wait_start
            holder = _read_suite_holder(dir_fd)
            holder_repo = str(holder.get("repo") or "unknown")
            raw_pid = holder.get("pid")
            holder_pid = raw_pid if isinstance(raw_pid, int) and raw_pid > 0 else None
            started_epoch = holder.get("started_epoch")

            if holder_pid is not None:
                try:
                    os.kill(holder_pid, 0)
                    dead_holder_since = None
                except ProcessLookupError:
                    if dead_holder_since is None:
                        dead_holder_since = now
                    elif not dead_holder_warned and (now - dead_holder_since) > _DEAD_HOLDER_WARN_S:
                        print(
                            f"[test-queue] WARNING: holder PID={holder_pid} repo='{holder_repo}' "
                            "non attivo ma suite.lock ancora bloccato (>5s).",
                            file=sys.stderr,
                            flush=True,
                        )
                        dead_holder_warned = True
                except PermissionError:
                    dead_holder_since = None

            if (now - last_log_t) >= _QUEUE_LOG_INTERVAL_S:
                pos = max(1, ahead)
                holder_elapsed = (
                    int(max(0.0, time.time() - float(started_epoch)))
                    if isinstance(started_epoch, (int, float))
                    else 0
                )
                pid_disp = str(holder_pid) if holder_pid is not None else "unknown"
                print(
                    f"[test-queue] In coda (#{pos}): '{repo_name}' (PID {os.getpid()}) attende "
                    f"repo='{holder_repo}' PID={pid_disp} attivo da {holder_elapsed}s "
                    f"(attesa max {int(eff_timeout)}s, esclusa dal test_timeout)...",
                    file=sys.stderr,
                    flush=True,
                )
                last_log_t = now

            if wait_elapsed >= eff_timeout:
                raise QueueTimeoutError(
                    f"Timeout coda test ({eff_timeout}s) atteso repo='{holder_repo}' PID={holder_pid}"
                )

            time.sleep(min(_POLL_INTERVAL_S, max(0.005, eff_timeout - wait_elapsed)))

        queue_wait_s = round(time.monotonic() - t_wait_start, 3)
        holder_json = json.dumps({
            "repo": repo_name,
            "repo_root": str(repo_root),
            "pid": os.getpid(),
            "cwd": os.getcwd(),
            "started_epoch": time.time(),
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "cmd": cmd[:300],
        })
        os.lseek(suite_fd, 0, os.SEEK_SET)
        os.ftruncate(suite_fd, 0)
        os.write(suite_fd, holder_json.encode("utf-8"))

        prev_lock_held = os.environ.get(ANTIGRAVITY_TEST_LOCK_HELD_ENV)
        os.environ[ANTIGRAVITY_TEST_LOCK_HELD_ENV] = lock_realpath
        env_modified = True

        yield QueueAcquisition(
            acquired=True,
            reentrant=False,
            queue_wait_s=queue_wait_s,
            lock_path=lock_realpath,
            error=None,
        )
    finally:
        if env_modified:
            if prev_lock_held is None:
                os.environ.pop(ANTIGRAVITY_TEST_LOCK_HELD_ENV, None)
            else:
                os.environ[ANTIGRAVITY_TEST_LOCK_HELD_ENV] = prev_lock_held

        # Truncate and unlock suite.lock ONLY if this caller acquired it (never on QueueTimeoutError).
        if suite_locked and suite_fd is not None:
            try:
                os.lseek(suite_fd, 0, os.SEEK_SET)
                os.ftruncate(suite_fd, 0)
            except OSError:
                pass
            try:
                fcntl.flock(suite_fd, fcntl.LOCK_UN)
            except OSError:
                pass

        if suite_fd is not None:
            try:
                os.close(suite_fd)
            except OSError:
                pass

        if own_ticket_name is not None and dir_fd >= 0:
            try:
                os.unlink(own_ticket_name, dir_fd=dir_fd)
            except (FileNotFoundError, OSError):
                pass

        if ticket_fd is not None:
            try:
                fcntl.flock(ticket_fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(ticket_fd)
            except OSError:
                pass

        if dir_fd >= 0:
            try:
                os.close(dir_fd)
            except OSError:
                pass


def _read_proc_stat_cpu_totals() -> tuple[int, int] | None:
    try:
        with open("/proc/stat", "r", encoding="utf-8", errors="replace") as fh:
            first = fh.readline().strip()
        parts = first.split()
        if len(parts) < 5 or parts[0] != "cpu":
            return None
        nums = [int(x) for x in parts[1:]]
        idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
        # Linux /proc/stat already accounts guest/guest_nice inside user/nice; sum first 8 fields.
        total = sum(nums[:8])
        return total, idle
    except (OSError, ValueError, IndexError):
        return None


def _sample_proc_stat_busy_cores(cpu_count: int, sample_s: float = 0.12) -> float | None:
    s1 = _read_proc_stat_cpu_totals()
    if s1 is None:
        return None
    time.sleep(sample_s)
    s2 = _read_proc_stat_cpu_totals()
    if s2 is None:
        return None
    d_total = s2[0] - s1[0]
    d_idle = s2[1] - s1[1]
    if d_total <= 0:
        return None
    busy_frac = max(0.0, min(1.0, (d_total - d_idle) / float(d_total)))
    return busy_frac * float(max(1, cpu_count))


def detect_node_hardware() -> NodeHardware:
    """Detect effective CPU count (affinity + cgroup), RAM (proc + cgroup), and 1m load average."""
    try:
        cpu_count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpu_count = os.cpu_count() or 1
    cpu_count = max(1, cpu_count)

    try:
        raw_cpu_max = Path("/sys/fs/cgroup/cpu.max").read_text(encoding="utf-8").strip().split()
        if len(raw_cpu_max) == 2 and raw_cpu_max[0] != "max":
            quota, period = int(raw_cpu_max[0]), int(raw_cpu_max[1])
            if quota > 0 and period > 0:
                cpu_count = min(cpu_count, max(1, quota // period))
    except (OSError, ValueError):
        try:
            q_val = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text(encoding="utf-8").strip())
            p_val = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text(encoding="utf-8").strip())
            if q_val > 0 and p_val > 0:
                cpu_count = min(cpu_count, max(1, q_val // p_val))
        except (OSError, ValueError):
            pass

    total_mem_mb = 0
    avail_mem_mb = 0
    try:
        meminfo_kb: dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split(":", 1)
            if len(parts) != 2:
                continue
            num_tok = parts[1].strip().split()[0]
            if num_tok.isdigit():
                meminfo_kb[parts[0].strip()] = int(num_tok)
        if "MemTotal" in meminfo_kb:
            total_mem_mb = meminfo_kb["MemTotal"] // 1024
        if "MemAvailable" in meminfo_kb:
            avail_mem_mb = meminfo_kb["MemAvailable"] // 1024
        elif any(k in meminfo_kb for k in ("MemFree", "Buffers", "Cached")):
            avail_mem_mb = (
                meminfo_kb.get("MemFree", 0)
                + meminfo_kb.get("Buffers", 0)
                + meminfo_kb.get("Cached", 0)
            ) // 1024
    except (OSError, ValueError, IndexError):
        pass

    try:
        raw_mem_max = Path("/sys/fs/cgroup/memory.max").read_text(encoding="utf-8").strip()
        if raw_mem_max != "max" and raw_mem_max.isdigit():
            cg_total_bytes = int(raw_mem_max)
            cg_total_mb = cg_total_bytes // (1024 * 1024)
            total_mem_mb = min(total_mem_mb, cg_total_mb) if total_mem_mb > 0 else cg_total_mb
            try:
                raw_mem_cur = Path("/sys/fs/cgroup/memory.current").read_text(encoding="utf-8").strip()
                if raw_mem_cur.isdigit():
                    cg_avail_mb = max(0, (cg_total_bytes - int(raw_mem_cur)) // (1024 * 1024))
                    avail_mem_mb = min(avail_mem_mb, cg_avail_mb) if avail_mem_mb > 0 else cg_avail_mb
            except OSError:
                pass
    except OSError:
        pass

    try:
        load_1m = float(os.getloadavg()[0])
    except (AttributeError, OSError):
        load_1m = 0.0
    if load_1m > 1.5:
        instant_busy = _sample_proc_stat_busy_cores(cpu_count)
        if instant_busy is not None:
            load_1m = min(load_1m, instant_busy)

    return NodeHardware(
        cpu_count=cpu_count,
        total_mem_mb=total_mem_mb,
        avail_mem_mb=avail_mem_mb,
        load_1m=load_1m,
    )


def _reject_json_constant(token: str) -> None:
    raise RunnerConfigError(f"Non-finite JSON constant '{token}' rejected in test_runner.json")


def _validate_int(data: dict, key: str, default: int, lo: int, hi: int) -> int:
    if key not in data:
        return default
    val = data[key]
    if isinstance(val, bool) or not isinstance(val, int) or not (lo <= val <= hi):
        raise RunnerConfigError(f"Field '{key}' must be an int in [{lo}, {hi}], got {val!r}")
    return val


def _validate_opt_int(data: dict, key: str, lo: int, hi: int) -> int | None:
    if key not in data or data[key] is None:
        return None
    return _validate_int(data, key, lo, lo, hi)


def _validate_float(data: dict, key: str, default: float, lo: float, hi: float) -> float:
    if key not in data:
        return default
    val = data[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise RunnerConfigError(f"Field '{key}' must be a finite number in [{lo}, {hi}], got {val!r}")
    fval = float(val)
    if not (lo <= fval <= hi):
        raise RunnerConfigError(f"Field '{key}' out of range [{lo}, {hi}]: {fval}")
    return fval


def _validate_rel_patterns(data: dict, key: str) -> tuple[str, ...]:
    if key not in data:
        return ()
    raw = data[key]
    if not isinstance(raw, list):
        raise RunnerConfigError(f"Field '{key}' must be a list of relative paths/globs")
    cleaned: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise RunnerConfigError(f"Invalid empty entry in '{key}': {item!r}")
        if "\x00" in item or "\\" in item or item.startswith("/") or item.startswith("-"):
            raise RunnerConfigError(f"Unsafe path/flag pattern in '{key}': {item!r}")
        if ".." in PurePosixPath(item).parts or ".." in item.split("/"):
            raise RunnerConfigError(f"Parent traversal '..' forbidden in '{key}': {item!r}")
        cleaned.append(item)
    return tuple(cleaned)


def _build_clean_ci_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return a copy of base_env stripped of secret-like and GIT_* variables."""
    src = os.environ if base_env is None else base_env
    clean: dict[str, str] = {}
    for key, val in src.items():
        upper = key.upper()
        if upper.startswith("GIT_") or any(tok in upper for tok in _SECRET_ENV_SUBSTRINGS):
            continue
        clean[key] = val
    return clean


def _validate_env_map(data: dict) -> dict[str, str]:
    if "env" not in data:
        return {}
    raw = data["env"]
    if not isinstance(raw, dict):
        raise RunnerConfigError("Field 'env' must be a JSON object mapping string keys to string values")
    cleaned: dict[str, str] = {}
    for key, val in raw.items():
        if not isinstance(key, str) or not isinstance(val, str):
            raise RunnerConfigError(f"Entries in 'env' must be string->string, got {key!r}: {val!r}")
        if "\x00" in val:
            raise RunnerConfigError(f"NUL byte forbidden in env value for '{key}'")
        if not _ENV_KEY_RE.fullmatch(key):
            raise RunnerConfigError(f"Invalid env variable name '{key}'")
        upper = key.upper()
        if any(tok in upper for tok in _SECRET_ENV_SUBSTRINGS):
            raise RunnerConfigError(f"Secret-like env variable '{key}' forbidden in 'env'")
        if upper in _HIJACK_ENV_EXACT:
            raise RunnerConfigError(f"Runtime hijack env variable '{key}' forbidden in 'env'")
        if upper.startswith("GIT_") or upper.startswith("ANTIGRAVITY_TEST_"):
            raise RunnerConfigError(f"Reserved env variable '{key}' forbidden in 'env'")
        if is_allowed_solver_env_var(upper):
            raise RunnerConfigError(f"Solver env variable '{key}' must use 'solver_env_var', not 'env'")
        cleaned[key] = val
    return cleaned


def _validate_pre_checks(data: dict) -> tuple[tuple[str, ...], ...]:
    if "pre_checks" not in data:
        return ()
    raw = data["pre_checks"]
    if not isinstance(raw, list):
        raise RunnerConfigError("Field 'pre_checks' must be a list of command token lists")
    if len(raw) > _MAX_PRE_CHECKS:
        raise RunnerConfigError(f"Field 'pre_checks' exceeds maximum of {_MAX_PRE_CHECKS} commands")
    cleaned: list[tuple[str, ...]] = []
    for entry in raw:
        if not isinstance(entry, list) or not entry:
            raise RunnerConfigError(f"Each 'pre_checks' entry must be a non-empty list of strings: {entry!r}")
        tokens: list[str] = []
        for tok in entry:
            if not isinstance(tok, str) or not tok.strip() or "\x00" in tok:
                raise RunnerConfigError(f"Invalid command token in 'pre_checks': {tok!r}")
            tokens.append(tok)
        cleaned.append(tuple(tokens))
    return tuple(cleaned)


def load_test_runner_config(repo_root: str) -> RunnerConfig:
    """Load and fail-closed validate optional .agents/test_runner.json."""
    agents_dir = Path(repo_root) / ".agents"
    try:
        st_agents = os.lstat(agents_dir)
    except FileNotFoundError:
        return RunnerConfig()
    except OSError as exc:
        raise RunnerConfigError(f"Failed inspecting .agents directory: {exc}") from exc

    if stat.S_ISLNK(st_agents.st_mode):
        raise RunnerConfigError("Symlinked .agents directory rejected (fail-closed)")
    if not stat.S_ISDIR(st_agents.st_mode):
        raise RunnerConfigError(".agents must be a directory")

    try:
        dir_fd = os.open(agents_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError as exc:
        raise RunnerConfigError(f"Failed opening .agents securely: {exc}") from exc

    try:
        try:
            cfg_fd = os.open("test_runner.json", os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=dir_fd)
        except FileNotFoundError:
            return RunnerConfig()
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise RunnerConfigError("Symlinked .agents/test_runner.json rejected (fail-closed)") from exc
            raise RunnerConfigError(f"Failed opening .agents/test_runner.json: {exc}") from exc

        try:
            os.set_inheritable(cfg_fd, False)
            st_cfg = os.fstat(cfg_fd)
            if not stat.S_ISREG(st_cfg.st_mode):
                raise RunnerConfigError(".agents/test_runner.json is not a regular file")
            if st_cfg.st_size > _MAX_CONFIG_BYTES:
                raise RunnerConfigError(f".agents/test_runner.json exceeds {_MAX_CONFIG_BYTES} bytes")
            chunks: list[bytes] = []
            total_read = 0
            while True:
                part = os.read(cfg_fd, _MAX_CONFIG_BYTES + 1 - total_read)
                if not part:
                    break
                chunks.append(part)
                total_read += len(part)
                if total_read > _MAX_CONFIG_BYTES:
                    raise RunnerConfigError(f".agents/test_runner.json exceeds {_MAX_CONFIG_BYTES} bytes")
            raw_text = b"".join(chunks).decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise RunnerConfigError(f".agents/test_runner.json must be valid UTF-8: {exc}") from exc
        finally:
            os.close(cfg_fd)
    finally:
        os.close(dir_fd)

    try:
        parsed = json.loads(raw_text, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        raise RunnerConfigError(f"Malformed JSON in .agents/test_runner.json: {exc}") from exc

    if not isinstance(parsed, dict):
        raise RunnerConfigError(".agents/test_runner.json root must be a JSON object")

    unknown = sorted(set(parsed.keys()) - _ALLOWED_CONFIG_KEYS)
    if unknown:
        raise RunnerConfigError(f"Unknown keys in .agents/test_runner.json: {unknown}")

    for bkey in ("parallel", "isolate_test_database_url"):
        if bkey in parsed and not isinstance(parsed[bkey], bool):
            raise RunnerConfigError(f"Field '{bkey}' must be bool, got {parsed[bkey]!r}")

    parallel = parsed.get("parallel", True)
    isolate_db = parsed.get("isolate_test_database_url", False)
    min_workers = _validate_int(parsed, "min_workers", 1, 1, 64)
    max_workers = _validate_opt_int(parsed, "max_workers", 1, 64)
    if max_workers is not None and min_workers > max_workers:
        raise RunnerConfigError(f"min_workers ({min_workers}) > max_workers ({max_workers})")
    threads_per_worker = _validate_int(parsed, "threads_per_worker", 1, 1, 16)
    worker_mem_mb = _validate_int(parsed, "worker_mem_mb", 384, 128, 8192)
    solver_workers_cap = _validate_opt_int(parsed, "solver_workers_cap", 1, 64)

    solver_env_var = parsed.get("solver_env_var")
    if solver_env_var is not None:
        if not isinstance(solver_env_var, str) or not is_allowed_solver_env_var(solver_env_var):
            raise RunnerConfigError(
                f"solver_env_var '{solver_env_var}' not allowed "
                f"(expected {sorted(_ALLOWED_SOLVER_EXACT)} or *_NUM_SEARCH_WORKERS)"
            )

    module_timeout_s = _validate_float(parsed, "module_timeout_s", 180.0, 5.0, 1800.0)
    per_test_dump_timeout_s = _validate_float(parsed, "per_test_dump_timeout_s", 60.0, 0.0, 600.0)
    durations = _validate_int(parsed, "durations", 5, 0, 50)
    serial_modules = _validate_rel_patterns(parsed, "serial_modules")
    ignore_globs = _validate_rel_patterns(parsed, "ignore_globs")
    env_map = _validate_env_map(parsed)
    pre_checks = _validate_pre_checks(parsed)
    fast_globs = _validate_rel_patterns(parsed, "fast_globs")

    return RunnerConfig(
        parallel=parallel,
        max_workers=max_workers,
        min_workers=min_workers,
        threads_per_worker=threads_per_worker,
        worker_mem_mb=worker_mem_mb,
        solver_workers_cap=solver_workers_cap,
        solver_env_var=solver_env_var,
        module_timeout_s=module_timeout_s,
        per_test_dump_timeout_s=per_test_dump_timeout_s,
        durations=durations,
        isolate_test_database_url=isolate_db,
        serial_modules=serial_modules,
        ignore_globs=ignore_globs,
        env=env_map,
        pre_checks=pre_checks,
        fast_globs=fast_globs,
    )


def compute_auto_tune_plan(
    repo_root: str,
    hw: NodeHardware | None = None,
    config: RunnerConfig | None = None,
) -> AutoTunePlan:
    """Compute hardware-aware worker count and thread-cap environment."""
    cfg = config if config is not None else load_test_runner_config(repo_root)
    node_hw = hw if hw is not None else detect_node_hardware()

    cpu_count = max(1, node_hw.cpu_count)
    reserve_cores = 2.0 if cpu_count >= 8 else (1.0 if cpu_count >= 4 else 0.0)
    load_penalty = max(0.0, node_hw.load_1m - 0.5)
    usable_cores = max(1.0, float(cpu_count) - reserve_cores - load_penalty)
    max_by_cpu = max(1, int(usable_cores // cfg.threads_per_worker))

    reserve_mem_mb = min(1536, int(node_hw.total_mem_mb * 0.15)) if node_hw.total_mem_mb > 0 else 512
    if node_hw.avail_mem_mb > 0:
        max_by_mem = max(1, int(max(0, node_hw.avail_mem_mb - reserve_mem_mb) // cfg.worker_mem_mb))
    else:
        max_by_mem = 64

    default_cap = min(12, max(1, cpu_count - 2)) if cpu_count >= 8 else max(1, cpu_count)
    cap = cfg.max_workers if cfg.max_workers is not None else default_cap
    if not cfg.parallel:
        workers = 1
    else:
        workers = max(cfg.min_workers, min(max_by_cpu, max_by_mem, cap))

    t_str = str(cfg.threads_per_worker)
    thread_env = {var: t_str for var in THREAD_CAP_ENV_VARS}
    thread_env["ANTIGRAVITY_TEST_WORKERS"] = str(workers)
    thread_env["ANTIGRAVITY_TEST_THREADS"] = t_str

    parallel_extra_env: dict[str, str] = {}
    if cfg.solver_env_var:
        s_cap = cfg.solver_workers_cap if cfg.solver_workers_cap is not None else cfg.threads_per_worker
        parallel_extra_env[cfg.solver_env_var] = str(s_cap)

    return AutoTunePlan(
        workers=workers,
        threads_per_worker=cfg.threads_per_worker,
        thread_env=thread_env,
        parallel_extra_env=parallel_extra_env,
        hardware=node_hw,
        config=cfg,
    )


def _is_python_exe(exe_base: str) -> bool:
    return exe_base == "python" or (exe_base.startswith("python") and exe_base[6:].replace(".", "").isdigit())


def _is_pytest_exe(exe_base: str) -> bool:
    return exe_base == "pytest" or exe_base.startswith("pytest-")


def parse_pytest_command(cmd_args: list[str]) -> PytestCommandSpec | None:
    """Parse direct, python -m, or uv run pytest invocations; return None for fallback."""
    if not cmd_args:
        return None

    runner_kind = "direct"
    uv_exe: str | None = None
    uv_opts: list[str] = []
    sub = list(cmd_args)

    if os.path.basename(cmd_args[0]) == "uv" and len(cmd_args) >= 2 and cmd_args[1] == "run":
        runner_kind = "uv_run"
        uv_exe = cmd_args[0]
        i = 2
        while i < len(cmd_args):
            tok = cmd_args[i]
            if tok == "--":
                i += 1
                break
            flag_base = tok.split("=", 1)[0]
            if "=" not in tok and flag_base in _UV_RUN_VAL_FLAGS and i + 1 < len(cmd_args):
                uv_opts.extend((tok, cmd_args[i + 1]))
                i += 2
                continue
            if tok.startswith("-"):
                uv_opts.append(tok)
                i += 1
                continue
            break
        sub = cmd_args[i:]
        if not sub:
            return None

    first_base = os.path.basename(sub[0])
    if _is_pytest_exe(first_base):
        pytest_prefix = (sub[0],)
        rest = sub[1:]
    elif _is_python_exe(first_base) and len(sub) >= 3 and sub[1] == "-m" and sub[2] == "pytest":
        if runner_kind == "direct":
            runner_kind = "python_m"
        pytest_prefix = (sub[0], "-m", "pytest")
        rest = sub[3:]
    else:
        return None

    pytest_flags: list[str] = []
    target_args: list[str] = []
    ignore_args: list[str] = []
    ignore_globs: list[str] = []
    has_filter = False
    has_no_cacheprovider = False
    has_durations = False
    has_faulthandler_timeout = False
    has_cov = False
    has_cov_append = False
    maxfail: int | None = None
    after_double_dash = False

    i = 0
    while i < len(rest):
        tok = rest[i]
        if after_double_dash:
            if "::" in tok:
                return None
            target_args.append(tok)
            i += 1
            continue
        if tok == "--":
            after_double_dash = True
            i += 1
            continue

        flag_base = tok.split("=", 1)[0]
        if (
            tok in _INCOMPATIBLE_PYTEST_EXACT
            or tok.startswith(_INCOMPATIBLE_PYTEST_PREFIXES)
            or (tok.startswith("-n") and not tok.startswith("--"))
        ):
            return None
        if flag_base == "--cov":
            has_cov = True
        if flag_base == "--cov-append":
            has_cov_append = True

        if tok.startswith("-"):
            if tok == "-k" or (tok.startswith("-k") and not tok.startswith("--")):
                has_filter = True
            elif tok == "-m" or (tok.startswith("-m") and not tok.startswith("--")):
                has_filter = True
            if tok in ("-x", "--exitfirst"):
                maxfail = 1
            elif tok.startswith("-") and not tok.startswith("--") and tok[1:2] not in ("k", "m", "o", "c", "W", "p", "r"):
                if "x" in tok[1:]:
                    maxfail = 1

            if tok == "--durations" or tok.startswith("--durations="):
                has_durations = True
            if tok.startswith("--maxfail="):
                raw_mf = tok.split("=", 1)[1]
                if raw_mf.isdigit() and int(raw_mf) > 0:
                    maxfail = int(raw_mf)

            if "=" not in tok and tok in _PYTEST_VAL_FLAGS and i + 1 < len(rest):
                val = rest[i + 1]
                pytest_flags.extend((tok, val))
                if tok == "--ignore":
                    ignore_args.append(val)
                elif tok == "--ignore-glob":
                    ignore_globs.append(val)
                elif tok == "-p" and val == "no:cacheprovider":
                    has_no_cacheprovider = True
                elif tok == "-o" and val.startswith("faulthandler" + "_timeout="):
                    has_faulthandler_timeout = True
                elif tok == "--maxfail" and val.isdigit() and int(val) > 0:
                    maxfail = int(val)
                i += 2
                continue

            pytest_flags.append(tok)
            if tok.startswith("--ignore="):
                ignore_args.append(tok.split("=", 1)[1])
            elif tok.startswith("--ignore-glob="):
                ignore_globs.append(tok.split("=", 1)[1])
            elif tok == "-pno:cacheprovider":
                has_no_cacheprovider = True
            elif tok.startswith("-o" + "faulthandler" + "_timeout="):
                has_faulthandler_timeout = True
            i += 1
            continue

        if "::" in tok:
            return None
        target_args.append(tok)
        i += 1

    if has_cov and not has_cov_append:
        return None

    return PytestCommandSpec(
        runner_kind=runner_kind,
        uv_exe=uv_exe,
        uv_opts=tuple(uv_opts),
        pytest_prefix=pytest_prefix,
        pytest_flags=tuple(pytest_flags),
        target_args=tuple(target_args),
        ignore_args=tuple(ignore_args),
        ignore_globs=tuple(ignore_globs),
        has_filter=has_filter,
        has_no_cacheprovider=has_no_cacheprovider,
        has_durations=has_durations,
        has_faulthandler_timeout=has_faulthandler_timeout,
        maxfail=maxfail,
    )


def _is_test_filename(fname: str) -> bool:
    return (fname.startswith("test_") and fname.endswith(".py")) or fname.endswith("_test.py")


def _matches_any_glob(rel_path: str, globs: list[str]) -> bool:
    posix = PurePosixPath(rel_path)
    base = os.path.basename(rel_path)
    for pat in globs:
        if fnmatch.fnmatch(rel_path, pat) or fnmatch.fnmatch(base, pat) or posix.match(pat):
            return True
        if pat.startswith("**/") and fnmatch.fnmatch(rel_path, pat[3:]):
            return True
    return False


def _default_test_targets(root: Path) -> list[str]:
    ini_path = root / "pytest.ini"
    if ini_path.is_file() and not ini_path.is_symlink():
        cp = configparser.ConfigParser()
        try:
            cp.read(ini_path, encoding="utf-8")
            if cp.has_option("pytest", "testpaths"):
                raw = cp.get("pytest", "testpaths").strip()
                if raw:
                    return raw.replace(",", " ").split()
        except (configparser.Error, OSError):
            pass
    if (root / "tests").is_dir():
        return ["tests"]
    return ["."]


def discover_test_files(
    repo_root: str,
    target_args: list[str],
    ignore_args: list[str],
    ignore_globs: list[str],
) -> list[str]:
    """Discover pytest test files under targets, excluding ignores, sorted longest-file-first."""
    root = Path(repo_root).resolve()
    eff_targets = list(target_args) if target_args else _default_test_targets(root)
    norm_ignores = [os.path.normpath(ig).replace("\\", "/").lstrip("./") for ig in ignore_args if ig]

    seen: set[str] = set()
    sized: list[tuple[int, str]] = []

    def _maybe_add(file_path: Path) -> None:
        try:
            rel = file_path.resolve().relative_to(root).as_posix()
        except ValueError:
            return
        if rel in seen:
            return
        for ig in norm_ignores:
            if rel == ig or rel.startswith(ig.rstrip("/") + "/"):
                return
        if ignore_globs and _matches_any_glob(rel, ignore_globs):
            return
        try:
            size = file_path.stat().st_size
        except OSError:
            size = 0
        seen.add(rel)
        sized.append((size, rel))

    for targ in eff_targets:
        t_path = (root / targ).resolve()
        if t_path.is_file() and not t_path.is_symlink():
            if t_path.suffix == ".py":
                _maybe_add(t_path)
        elif t_path.is_dir() and not t_path.is_symlink():
            for dirpath, dirnames, filenames in os.walk(t_path, followlinks=False):
                dirnames[:] = sorted(
                    d for d in dirnames
                    if d not in _IGNORED_DISCOVERY_DIRS and not os.path.islink(os.path.join(dirpath, d))
                )
                for fname in sorted(filenames):
                    fpath = Path(dirpath) / fname
                    if _is_test_filename(fname) and not fpath.is_symlink():
                        _maybe_add(fpath)

    sized.sort(key=lambda item: (-item[0], item[1]))
    return [rel for _, rel in sized]


def _kill_pgid(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass
    except OSError:
        pass


def _execute_module_pool(
    *,
    repo_root: str,
    pytest_prefix: list[str],
    pytest_flags: list[str],
    has_filter: bool,
    has_no_cacheprovider: bool,
    has_durations: bool,
    has_faulthandler_timeout: bool,
    maxfail: int | None,
    parallel_modules: list[str],
    serial_modules: list[str],
    workers: int,
    module_timeout_s: float,
    per_test_dump_timeout_s: float,
    durations: int,
    isolate_test_database_url: bool,
    parallel_extra_env: dict[str, str],
    thread_env: dict[str, str],
    base_env: dict[str, str],
    run_tmp_root: Path,
    remaining_timeout: float,
    install_signal_handlers: bool = False,
) -> dict:
    t0 = time.monotonic()
    global_deadline = t0 + max(0.0, remaining_timeout)
    total_modules = len(parallel_modules) + len(serial_modules)
    eff_workers = min(max(1, workers), len(parallel_modules)) if parallel_modules else 1

    active_pgids: set[int] = set()
    active_pgids_lock = threading.Lock()
    shutting_down = False
    stop_event = threading.Event()
    worker_counter = 0
    counter_lock = threading.Lock()
    fail_count = 0
    fail_lock = threading.Lock()

    stop_r = stop_w = -1
    stop_requested = False
    prev_sigterm = prev_sigint = None
    ctrl_thread: threading.Thread | None = None

    def _kill_all_active() -> None:
        nonlocal shutting_down
        with active_pgids_lock:
            shutting_down = True
            pgids = list(active_pgids)
        stop_event.set()
        for pgid in pgids:
            _kill_pgid(pgid, signal.SIGKILL)

    if install_signal_handlers:
        stop_r, stop_w = os.pipe()
        os.set_blocking(stop_w, False)

        def _sig_handler(signum: int, frame: object) -> None:
            nonlocal stop_requested
            stop_requested = True
            try:
                os.write(stop_w, b"\x01")
            except OSError:
                pass

        prev_sigterm = signal.signal(signal.SIGTERM, _sig_handler)
        prev_sigint = signal.signal(signal.SIGINT, _sig_handler)

        def _control_loop() -> None:
            while True:
                try:
                    data = os.read(stop_r, 64)
                    if not data:
                        break
                except OSError:
                    break
                if stop_requested:
                    _kill_all_active()
                    break

        ctrl_thread = threading.Thread(target=_control_loop, daemon=True)
        ctrl_thread.start()

    def _run_module(mod_rel: str, is_serial: bool) -> dict:
        nonlocal worker_counter, fail_count
        if stop_event.is_set() or time.monotonic() >= global_deadline:
            return {
                "module": mod_rel,
                "status": "skipped",
                "returncode": 0,
                "duration_s": 0.0,
                "output": "",
            }

        with counter_lock:
            idx = worker_counter
            worker_counter += 1

        w_tmp = run_tmp_root / f"w_{idx}"
        w_tmp.mkdir(mode=0o700, exist_ok=True)
        mod_env = dict(base_env)
        mod_env.update(thread_env)
        mod_env["ANTIGRAVITY_TEST_WORKERS"] = str(eff_workers)
        if not is_serial and eff_workers > 1:
            for k, v in parallel_extra_env.items():
                mod_env.setdefault(k, v)
        mod_env["TMPDIR"] = str(w_tmp)
        mod_env["TEMP"] = str(w_tmp)
        mod_env["TMP"] = str(w_tmp)
        mod_env["PYTHONDONTWRITEBYTECODE"] = "1"
        mod_env.pop("PUSH_GATE_MAIN_REPO_ROOT", None)
        if isolate_test_database_url:
            mod_env["TEST_DATABASE_URL"] = f"sqlite:///{w_tmp}/test_suite.db"
            mod_env.pop("DATABASE_URL", None)

        mod_cmd = list(pytest_prefix) + list(pytest_flags)
        if not has_no_cacheprovider:
            mod_cmd.extend(["-o", f"cache_dir={w_tmp}/pytest_cache"])
        if not has_durations and durations > 0:
            mod_cmd.append(f"--durations={durations}")
        if not has_faulthandler_timeout and per_test_dump_timeout_s > 0:
            mod_cmd.extend(["-o", f"faulthandler_timeout={per_test_dump_timeout_s}"])
        mod_cmd.append(mod_rel)

        mod_start = time.monotonic()
        proc: subprocess.Popen[str] | None = None
        with active_pgids_lock:
            if shutting_down or stop_event.is_set() or time.monotonic() >= global_deadline:
                return {
                    "module": mod_rel,
                    "status": "skipped",
                    "returncode": 0,
                    "duration_s": 0.0,
                    "output": "",
                }
            try:
                proc = subprocess.Popen(
                    mod_cmd,
                    cwd=repo_root,
                    env=mod_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    preexec_fn=os.setsid,
                )
            except FileNotFoundError as exc:
                stop_event.set()
                return {
                    "module": mod_rel,
                    "status": "file_not_found",
                    "returncode": 127,
                    "duration_s": round(time.monotonic() - mod_start, 3),
                    "output": str(exc),
                }
            except OSError as exc:
                stop_event.set()
                return {
                    "module": mod_rel,
                    "status": "invalid_cmd",
                    "returncode": 126,
                    "duration_s": round(time.monotonic() - mod_start, 3),
                    "output": str(exc),
                }
            active_pgids.add(proc.pid)

        try:
            mod_budget = min(module_timeout_s, max(0.05, global_deadline - time.monotonic()))
            out_data, _ = proc.communicate(timeout=mod_budget)
            mod_dur = round(time.monotonic() - mod_start, 3)
            rc = proc.returncode if proc.returncode is not None else 1
            if rc == 5 and has_filter:
                status = "deselected"
            elif rc == 0:
                status = "passed"
            else:
                status = "failed"
                with fail_lock:
                    fail_count += 1
                    if maxfail is not None and fail_count >= maxfail:
                        stop_event.set()
            return {
                "module": mod_rel,
                "status": status,
                "returncode": rc,
                "duration_s": mod_dur,
                "output": out_data or "",
            }
        except subprocess.TimeoutExpired as exc:
            _kill_pgid(proc.pid, signal.SIGKILL)
            tail_out, _ = proc.communicate()
            partial = ""
            if exc.output:
                partial = exc.output if isinstance(exc.output, str) else exc.output.decode("utf-8", errors="replace")
            combined = (partial + "\n" + (tail_out or "")).strip()
            stop_event.set()
            return {
                "module": mod_rel,
                "status": "timed_out",
                "returncode": 124,
                "duration_s": round(time.monotonic() - mod_start, 3),
                "output": combined,
            }
        finally:
            if proc is not None:
                with active_pgids_lock:
                    active_pgids.discard(proc.pid)

    results: list[dict] = []
    try:
        if parallel_modules:
            with concurrent.futures.ThreadPoolExecutor(max_workers=eff_workers) as pool:
                futures = [pool.submit(_run_module, mod, False) for mod in parallel_modules]
                for fut in concurrent.futures.as_completed(futures):
                    results.append(fut.result())

        if not stop_event.is_set() and not shutting_down:
            for mod in serial_modules:
                if stop_event.is_set() or time.monotonic() >= global_deadline:
                    break
                results.append(_run_module(mod, True))
    except BaseException:
        _kill_all_active()
        raise
    finally:
        if install_signal_handlers:
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
                signal.signal(signal.SIGINT, prev_sigint)
            except (ValueError, OSError):
                pass
            if stop_w >= 0:
                try:
                    os.write(stop_w, b"\x00")
                except OSError:
                    pass
                try:
                    os.close(stop_w)
                except OSError:
                    pass
            if ctrl_thread is not None:
                ctrl_thread.join(timeout=1.0)
            if stop_r >= 0:
                try:
                    os.close(stop_r)
                except OSError:
                    pass

    passed = sum(1 for r in results if r["status"] == "passed")
    failed_res = [r for r in results if r["status"] == "failed"]
    timed_out_res = [r for r in results if r["status"] == "timed_out"]
    file_not_found_res = [r for r in results if r["status"] == "file_not_found"]
    invalid_cmd_res = [r for r in results if r["status"] == "invalid_cmd"]
    deselected = sum(1 for r in results if r["status"] == "deselected")
    skipped_count = sum(1 for r in results if r["status"] == "skipped")
    executed_count = len(results) - skipped_count
    global_timed_out = stop_requested or (
        time.monotonic() >= global_deadline and executed_count < total_modules
    )
    if (
        executed_count < total_modules
        and not failed_res
        and not timed_out_res
        and not file_not_found_res
        and not invalid_cmd_res
    ):
        global_timed_out = True
    any_timed_out = bool(timed_out_res) or global_timed_out

    if file_not_found_res:
        overall_rc = 127
    elif invalid_cmd_res:
        overall_rc = 126
    elif any_timed_out:
        overall_rc = 124
    elif failed_res:
        overall_rc = int(failed_res[0]["returncode"]) or 1
    elif has_filter and passed == 0 and deselected == executed_count and executed_count > 0:
        overall_rc = 5
    else:
        overall_rc = 0

    report_lines: list[str] = []
    for r in file_not_found_res + invalid_cmd_res:
        report_lines.append(f"=== ERROR {r['module']} (rc={r['returncode']}) ===")
        report_lines.extend(r["output"].splitlines()[-10:])
    for r in timed_out_res:
        report_lines.append(f"=== TIMEOUT {r['module']} ({r['duration_s']}s) ===")
        out_lines = r["output"].splitlines()
        report_lines.extend(out_lines[-20:])
    for r in failed_res:
        report_lines.append(f"=== FAIL {r['module']} (rc={r['returncode']}, {r['duration_s']}s) ===")
        out_lines = r["output"].splitlines()
        report_lines.extend(out_lines[-25:])

    all_failed = file_not_found_res + invalid_cmd_res + timed_out_res + failed_res
    if all_failed:
        report_lines.append("Failed modules: " + ", ".join(r["module"] for r in all_failed))

    slowest = sorted(results, key=lambda r: -r["duration_s"])[:5]
    if slowest:
        report_lines.append("Top 5 slowest modules:")
        for item in slowest:
            report_lines.append(f"  {item['duration_s']:>7.3f}s  {item['module']} [{item['status']}]")

    dur_tag = f"--durations={durations}" if durations > 0 else "durations=0"
    report_lines.append(
        f"[test-runner] parallel workers={eff_workers} total={total_modules} "
        f"passed={passed} failed={len(failed_res)} deselected={deselected} "
        f"timed_out={len(timed_out_res)} {dur_tag}"
    )

    max_tail_lines = 300 if all_failed else 50
    tail = "\n".join(report_lines[-max_tail_lines:] if len(report_lines) > max_tail_lines else report_lines)
    return {
        "returncode": overall_rc,
        "timed_out": any_timed_out,
        "file_not_found": bool(file_not_found_res),
        "invalid_cmd": bool(invalid_cmd_res),
        "output_tail": tail,
        "duration_s": round(time.monotonic() - t0, 3),
        "workers_used": eff_workers,
    }


def _run_pool_from_spec(spec_path: str) -> int:
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    run_tmp_root = Path(spec["run_tmp_root"])
    pytest_prefix = list(spec.get("pytest_prefix") or []) or [sys.executable, "-m", "pytest"]
    res = _execute_module_pool(
        repo_root=spec["repo_root"],
        pytest_prefix=pytest_prefix,
        pytest_flags=list(spec["pytest_flags"]),
        has_filter=bool(spec["has_filter"]),
        has_no_cacheprovider=bool(spec["has_no_cacheprovider"]),
        has_durations=bool(spec["has_durations"]),
        has_faulthandler_timeout=bool(spec["has_faulthandler_timeout"]),
        maxfail=spec.get("maxfail"),
        parallel_modules=list(spec["parallel_modules"]),
        serial_modules=list(spec["serial_modules"]),
        workers=int(spec["workers"]),
        module_timeout_s=float(spec["module_timeout_s"]),
        per_test_dump_timeout_s=float(spec["per_test_dump_timeout_s"]),
        durations=int(spec["durations"]),
        isolate_test_database_url=bool(spec["isolate_test_database_url"]),
        parallel_extra_env=dict(spec.get("parallel_extra_env") or {}),
        thread_env=dict(spec.get("thread_env") or {}),
        base_env={**os.environ, **(spec.get("extra_base_env") or {})},
        run_tmp_root=run_tmp_root,
        remaining_timeout=float(spec["remaining_timeout"]),
        install_signal_handlers=True,
    )
    result_path = spec.get("result_path")
    if result_path:
        Path(result_path).write_text(json.dumps(res), encoding="utf-8")
    if res["output_tail"]:
        print(res["output_tail"])
    return int(res["returncode"])


def partition_modules_for_shard(modules: list[str], shard_index: int, shard_total: int) -> list[str]:
    """Deterministically partition modules into 1-based round-robin shards."""
    if isinstance(shard_index, bool) or isinstance(shard_total, bool):
        raise ValueError("shard_index and shard_total must be integers")
    if shard_total < 1 or shard_index < 1 or shard_index > shard_total:
        raise ValueError(f"Invalid shard {shard_index}/{shard_total}: require 1 <= shard_index <= shard_total")
    return [m for idx, m in enumerate(modules) if idx % shard_total == (shard_index - 1)]


def run_parallel_pytest(
    repo_root: str,
    cmd_args: list[str],
    timeout: float,
    env: dict[str, str],
    plan: AutoTunePlan | None = None,
    shard_index: int | None = None,
    shard_total: int | None = None,
) -> dict:
    """Execute pytest suite sharded longest-first across auto-tuned worker pool."""
    t0 = time.monotonic()
    if (shard_index is None) != (shard_total is None):
        raise ValueError("shard_index and shard_total must both be provided or both omitted")
    eff_plan = plan if plan is not None else compute_auto_tune_plan(repo_root)
    spec = parse_pytest_command(cmd_args)
    if spec is None:
        raise ValueError(f"Unsupported command for run_parallel_pytest: {cmd_args!r}")

    all_ignores = list(eff_plan.config.ignore_globs) + list(spec.ignore_globs)
    discovered = discover_test_files(repo_root, list(spec.target_args), list(spec.ignore_args), all_ignores)

    serial_patterns = list(eff_plan.config.serial_modules)
    serial_modules: list[str] = []
    parallel_modules: list[str] = []
    for mod in discovered:
        if serial_patterns and _matches_any_glob(mod, serial_patterns):
            serial_modules.append(mod)
        else:
            parallel_modules.append(mod)

    if shard_index is not None and shard_total is not None:
        parallel_modules = partition_modules_for_shard(parallel_modules, shard_index, shard_total)
        serial_modules = partition_modules_for_shard(serial_modules, shard_index, shard_total)

    if not parallel_modules and not serial_modules:
        return {
            "returncode": 0,
            "timed_out": False,
            "file_not_found": False,
            "invalid_cmd": False,
            "output_tail": "[test-runner] 0 modules selected; exiting 0.",
            "duration_s": round(time.monotonic() - t0, 3),
            "workers_used": 0,
        }

    merged_base_env = dict(env)
    if eff_plan.config.env:
        merged_base_env.update(eff_plan.config.env)

    run_tmp_root = Path(tempfile.mkdtemp(prefix="antigravity_pytest_run_"))
    os.chmod(run_tmp_root, 0o700)

    try:
        if spec.runner_kind == "uv_run":
            # Resolve uv run once in outer process; --pool-spec workers reuse sys.executable -m pytest.
            spec_file = run_tmp_root / "pool_spec.json"
            result_file = run_tmp_root / "pool_result.json"
            eff_workers = min(max(1, eff_plan.workers), len(parallel_modules)) if parallel_modules else 1
            spec_payload = {
                "repo_root": repo_root,
                "pytest_prefix": [],  # populated inside child via sys.executable -m pytest
                "pytest_flags": list(spec.pytest_flags),
                "has_filter": spec.has_filter,
                "has_no_cacheprovider": spec.has_no_cacheprovider,
                "has_durations": spec.has_durations,
                "has_faulthandler_timeout": spec.has_faulthandler_timeout,
                "maxfail": spec.maxfail,
                "parallel_modules": parallel_modules,
                "serial_modules": serial_modules,
                "workers": eff_workers,
                "module_timeout_s": eff_plan.config.module_timeout_s,
                "per_test_dump_timeout_s": eff_plan.config.per_test_dump_timeout_s,
                "durations": eff_plan.config.durations,
                "isolate_test_database_url": eff_plan.config.isolate_test_database_url,
                "parallel_extra_env": eff_plan.parallel_extra_env,
                "thread_env": eff_plan.thread_env,
                "extra_base_env": dict(eff_plan.config.env),
                "run_tmp_root": str(run_tmp_root),
                "remaining_timeout": float(timeout),
                "result_path": str(result_file),
            }
            spec_file.write_text(json.dumps(spec_payload), encoding="utf-8")

            pool_env = dict(merged_base_env)
            pool_env.update(eff_plan.thread_env)
            pool_env["PYTHONDONTWRITEBYTECODE"] = "1"
            outer_cmd = [
                spec.uv_exe or "uv",
                "run",
                *spec.uv_opts,
                "python3",
                str(Path(__file__).resolve()),
                "--pool-spec",
                str(spec_file),
            ]
            try:
                proc = subprocess.Popen(
                    outer_cmd,
                    cwd=repo_root,
                    env=pool_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    preexec_fn=os.setsid,
                )
            except FileNotFoundError as exc:
                return {
                    "returncode": 127,
                    "timed_out": False,
                    "file_not_found": True,
                    "invalid_cmd": False,
                    "output_tail": str(exc),
                    "duration_s": round(time.monotonic() - t0, 3),
                    "workers_used": 0,
                }
            except OSError as exc:
                return {
                    "returncode": 126,
                    "timed_out": False,
                    "file_not_found": False,
                    "invalid_cmd": True,
                    "output_tail": str(exc),
                    "duration_s": round(time.monotonic() - t0, 3),
                    "workers_used": 0,
                }
            try:
                out_data, _ = proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                _kill_pgid(proc.pid, signal.SIGTERM)
                try:
                    out_data, _ = proc.communicate(timeout=_POOL_GRACE_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    _kill_pgid(proc.pid, signal.SIGKILL)
                    out_data, _ = proc.communicate()
                lines = (out_data or "").splitlines()
                return {
                    "returncode": 124,
                    "timed_out": True,
                    "file_not_found": False,
                    "invalid_cmd": False,
                    "output_tail": "\n".join(lines[-50:] if len(lines) > 50 else lines),
                    "duration_s": round(time.monotonic() - t0, 3),
                    "workers_used": eff_workers,
                }
            except BaseException:
                _kill_pgid(proc.pid, signal.SIGTERM)
                try:
                    proc.communicate(timeout=_POOL_GRACE_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    _kill_pgid(proc.pid, signal.SIGKILL)
                    proc.communicate()
                raise

            if result_file.is_file() and not result_file.is_symlink():
                try:
                    res = json.loads(result_file.read_text(encoding="utf-8"))
                    res["duration_s"] = round(time.monotonic() - t0, 3)
                    return res
                except (OSError, ValueError):
                    pass

            lines = (out_data or "").splitlines()
            return {
                "returncode": proc.returncode if proc.returncode is not None else 1,
                "timed_out": False,
                "file_not_found": False,
                "invalid_cmd": False,
                "output_tail": "\n".join(lines[-50:] if len(lines) > 50 else lines),
                "duration_s": round(time.monotonic() - t0, 3),
                "workers_used": eff_workers,
            }

        return _execute_module_pool(
            repo_root=repo_root,
            pytest_prefix=list(spec.pytest_prefix),
            pytest_flags=list(spec.pytest_flags),
            has_filter=spec.has_filter,
            has_no_cacheprovider=spec.has_no_cacheprovider,
            has_durations=spec.has_durations,
            has_faulthandler_timeout=spec.has_faulthandler_timeout,
            maxfail=spec.maxfail,
            parallel_modules=parallel_modules,
            serial_modules=serial_modules,
            workers=eff_plan.workers,
            module_timeout_s=eff_plan.config.module_timeout_s,
            per_test_dump_timeout_s=eff_plan.config.per_test_dump_timeout_s,
            durations=eff_plan.config.durations,
            isolate_test_database_url=eff_plan.config.isolate_test_database_url,
            parallel_extra_env=eff_plan.parallel_extra_env,
            thread_env=eff_plan.thread_env,
            base_env=merged_base_env,
            run_tmp_root=run_tmp_root,
            remaining_timeout=float(timeout),
            install_signal_handlers=(threading.current_thread() is threading.main_thread()),
        )
    finally:
        shutil.rmtree(run_tmp_root, ignore_errors=True)


def _cmd_run_suite(cwd: str | None, as_json: bool) -> int:
    import push_gate  # noqa: PLC0415

    try:
        repo_root = push_gate.get_repo_root(cwd)
    except (subprocess.SubprocessError, OSError):
        repo_root = os.path.abspath(cwd or os.getcwd())

    cfg = push_gate.resolve_test_config(repo_root)
    test_cmd = cfg["test_cmd"]
    if test_cmd == "none" or (not test_cmd and cfg["no_tests_ok"]):
        payload = {"returncode": 0, "skipped": True, "queue_wait_s": 0.0, "workers_used": 0}
        print(json.dumps(payload) if as_json else "No tests configured (allowed).")
        return 0
    if cfg["no_env_error"]:
        payload = {"returncode": 1, "error": cfg["no_env_error"], "queue_wait_s": 0.0, "workers_used": 0}
        print(json.dumps(payload) if as_json else cfg["no_env_error"], file=sys.stdout if as_json else sys.stderr)
        return 1
    if not test_cmd:
        msg = "No test command configured or detected (no_tests_ok=False)"
        payload = {"returncode": 1, "error": msg, "queue_wait_s": 0.0, "workers_used": 0}
        print(json.dumps(payload) if as_json else msg, file=sys.stdout if as_json else sys.stderr)
        return 1

    # AB-SKL-010: --run delegates strictly to execute_repo_tests and NEVER writes push_gate_verified_tree.json.
    res = push_gate.execute_repo_tests(repo_root, test_cmd, timeout=cfg["timeout"])
    if as_json:
        print(json.dumps(res))
    elif res.get("output_tail"):
        print(res["output_tail"])
    rc = int(res.get("returncode", 1))
    if rc == 0 and (res.get("timed_out") or res.get("file_not_found") or res.get("invalid_cmd")):
        return 1
    return rc


def _run_lock_exec_child(cmd: list[str], repo_root: str, lock_path: str | None = None) -> int:
    """Run --lock-exec child in isolated process group and terminate it before releasing suite.lock."""
    child_env = os.environ.copy()
    if lock_path:
        child_env[ANTIGRAVITY_TEST_LOCK_HELD_ENV] = str(lock_path)
    try:
        proc = subprocess.Popen(cmd, cwd=repo_root, env=child_env, preexec_fn=os.setsid)
    except FileNotFoundError as exc:
        print(f"Command not found: {exc}", file=sys.stderr)
        return 127
    except OSError as exc:
        print(f"Failed executing command: {exc}", file=sys.stderr)
        return 126

    sig_received = 0
    is_main = threading.current_thread() is threading.main_thread()
    prev_sigterm = prev_sigint = None

    def _on_sig(signum: int, _frame: object) -> None:
        nonlocal sig_received
        sig_received = signum

    if is_main:
        prev_sigterm = signal.signal(signal.SIGTERM, _on_sig)
        prev_sigint = signal.signal(signal.SIGINT, _on_sig)

    try:
        while True:
            if sig_received:
                _kill_pgid(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=_POOL_GRACE_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    _kill_pgid(proc.pid, signal.SIGKILL)
                    proc.wait()
                return 128 + sig_received
            try:
                return int(proc.wait(timeout=0.1))
            except subprocess.TimeoutExpired:
                continue
    except BaseException:
        if proc.poll() is None:
            _kill_pgid(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=_POOL_GRACE_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                _kill_pgid(proc.pid, signal.SIGKILL)
                proc.wait()
        raise
    finally:
        if proc.poll() is None:
            _kill_pgid(proc.pid, signal.SIGKILL)
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
        if is_main:
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
                signal.signal(signal.SIGINT, prev_sigint)
            except (ValueError, OSError):
                pass


def _parse_shard_arg(raw: str) -> tuple[int, int]:
    parts = raw.split("/")
    if (
        len(parts) != 2
        or not (parts[0].isascii() and parts[0].isdigit())
        or not (parts[1].isascii() and parts[1].isdigit())
    ):
        raise ValueError(f"Invalid --shard value '{raw}': expected I/N")
    idx, total = int(parts[0]), int(parts[1])
    if total < 1 or idx < 1 or idx > total:
        raise ValueError(f"Invalid --shard value '{raw}': require 1 <= I <= N")
    return idx, total


def _resolve_ci_python(cwd: str) -> str:
    if sys.prefix != sys.base_prefix:
        return sys.executable
    venv_py = Path(cwd) / ".venv" / "bin" / "python"
    if venv_py.is_file() and os.access(venv_py, os.X_OK):
        return str(venv_py)
    return sys.executable


def _run_pre_checks(
    pre_checks: tuple[tuple[str, ...], ...],
    cwd: str,
    env: dict[str, str],
    timeout_s: float = _PRE_CHECK_TIMEOUT_S,
) -> dict | None:
    """Execute pre_checks sequentially without a shell; return failure dict on non-zero/timeout."""
    is_main = threading.current_thread() is threading.main_thread()
    for cmd_tuple in pre_checks:
        cmd = list(cmd_tuple)
        t0 = time.monotonic()
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=cwd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                start_new_session=True,
            )
        except FileNotFoundError as exc:
            return {
                "returncode": 127,
                "timed_out": False,
                "file_not_found": True,
                "invalid_cmd": False,
                "output_tail": f"pre_check not found: {cmd!r}: {exc}",
                "duration_s": round(time.monotonic() - t0, 3),
                "workers_used": 0,
            }
        except OSError as exc:
            return {
                "returncode": 126,
                "timed_out": False,
                "file_not_found": False,
                "invalid_cmd": True,
                "output_tail": f"pre_check failed to launch: {cmd!r}: {exc}",
                "duration_s": round(time.monotonic() - t0, 3),
                "workers_used": 0,
            }

        sig_received = 0
        prev_sigterm = prev_sigint = None

        def _on_sig(signum: int, _frame: object) -> None:
            nonlocal sig_received
            sig_received = signum
            _kill_pgid(proc.pid, signal.SIGKILL)

        if is_main:
            prev_sigterm = signal.signal(signal.SIGTERM, _on_sig)
            prev_sigint = signal.signal(signal.SIGINT, _on_sig)

        try:
            out_data, _ = proc.communicate(timeout=timeout_s)
            if sig_received:
                return {
                    "returncode": 128 + sig_received,
                    "timed_out": False,
                    "file_not_found": False,
                    "invalid_cmd": False,
                    "output_tail": (out_data or "").strip() or f"pre_check interrupted by signal {sig_received}",
                    "duration_s": round(time.monotonic() - t0, 3),
                    "workers_used": 0,
                }
            rc = int(proc.returncode if proc.returncode is not None else 1)
            if rc != 0:
                lines = (out_data or "").splitlines()
                return {
                    "returncode": rc,
                    "timed_out": False,
                    "file_not_found": False,
                    "invalid_cmd": False,
                    "output_tail": "\n".join(lines[-50:] if len(lines) > 50 else lines)
                    or f"pre_check failed (rc={rc}): {cmd!r}",
                    "duration_s": round(time.monotonic() - t0, 3),
                    "workers_used": 0,
                }
        except subprocess.TimeoutExpired as exc:
            _kill_pgid(proc.pid, signal.SIGKILL)
            tail_out, _ = proc.communicate()
            partial = ""
            if exc.output:
                partial = exc.output if isinstance(exc.output, str) else exc.output.decode("utf-8", errors="replace")
            combined = (partial + "\n" + (tail_out or "")).strip()
            lines = combined.splitlines()
            return {
                "returncode": 124,
                "timed_out": True,
                "file_not_found": False,
                "invalid_cmd": False,
                "output_tail": "\n".join(lines[-50:] if len(lines) > 50 else lines)
                or f"pre_check timed out after {timeout_s}s: {cmd!r}",
                "duration_s": round(time.monotonic() - t0, 3),
                "workers_used": 0,
            }
        except BaseException:
            _kill_pgid(proc.pid, signal.SIGKILL)
            try:
                proc.communicate(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
            raise
        finally:
            if proc.poll() is None:
                _kill_pgid(proc.pid, signal.SIGKILL)
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
            if is_main:
                try:
                    signal.signal(signal.SIGTERM, prev_sigterm)
                    signal.signal(signal.SIGINT, prev_sigint)
                except (ValueError, OSError):
                    pass
    return None


def _compute_ci_suite_timeout(cfg: RunnerConfig) -> float:
    """Compute global --ci suite timeout scaling with configured serial_modules."""
    return min(4800.0, max(600.0, cfg.module_timeout_s * max(4, len(cfg.serial_modules) + 2)))


def _cmd_ci(cwd: str | None, shard: tuple[int, int] | None, as_json: bool) -> int:
    """Standalone CI mode: never imports push_gate and never writes push_gate_verified_tree.json."""
    t0 = time.monotonic()
    eff_cwd = os.path.abspath(cwd or os.getcwd())
    try:
        cfg = load_test_runner_config(eff_cwd)
    except RunnerConfigError as exc:
        msg = f"RunnerConfigError: {exc}"
        payload = {"returncode": 1, "error": msg, "workers_used": 0, "duration_s": round(time.monotonic() - t0, 3)}
        print(json.dumps(payload) if as_json else msg, file=sys.stdout if as_json else sys.stderr)
        return 1

    clean_env = _build_clean_ci_env()
    if cfg.env:
        clean_env.update(cfg.env)

    pre_fail = _run_pre_checks(cfg.pre_checks, eff_cwd, clean_env)
    if pre_fail is not None:
        if as_json:
            print(json.dumps(pre_fail))
        elif pre_fail.get("output_tail"):
            print(pre_fail["output_tail"], file=sys.stderr)
        return int(pre_fail["returncode"]) or 1

    py_info = None
    try:
        import detect_stacks as _detect_stacks  # noqa: PLC0415

        stack_info = _detect_stacks.detect_stacks(eff_cwd)
        py_info = stack_info.get("python")
        test_paths = list(py_info["test_paths"]) if py_info else []
    except ImportError:
        fallback_targets = _default_test_targets(Path(eff_cwd))
        test_paths = discover_test_files(eff_cwd, fallback_targets, [], list(cfg.ignore_globs))

    if py_info and py_info.get("root_dir") not in (None, "."):
        sub_root = str((Path(eff_cwd) / str(py_info["root_dir"])).resolve())
        existing_pp = clean_env.get("PYTHONPATH", "")
        parts_pp = [p for p in existing_pp.split(os.pathsep) if p]
        if sub_root not in parts_pp:
            clean_env["PYTHONPATH"] = os.pathsep.join([sub_root, *parts_pp]) if parts_pp else sub_root

    if not test_paths:
        payload = {
            "returncode": 0,
            "skipped": True,
            "timed_out": False,
            "output_tail": "[test-runner] No Python tests detected; exiting 0.",
            "workers_used": 0,
            "duration_s": round(time.monotonic() - t0, 3),
        }
        print(json.dumps(payload) if as_json else payload["output_tail"])
        return 0

    py_exe = _resolve_ci_python(eff_cwd)
    plan = compute_auto_tune_plan(eff_cwd, config=cfg)
    shard_index, shard_total = shard if shard is not None else (None, None)
    cmd = [py_exe, "-m", "pytest", *test_paths, "-q", "--tb=short"]
    res = run_parallel_pytest(
        eff_cwd,
        cmd,
        timeout=_compute_ci_suite_timeout(cfg),
        env=clean_env,
        plan=plan,
        shard_index=shard_index,
        shard_total=shard_total,
    )
    if as_json:
        print(json.dumps(res))
    elif res.get("output_tail"):
        print(res["output_tail"])
    rc = int(res.get("returncode", 1))
    if rc == 0 and (res.get("timed_out") or res.get("file_not_found") or res.get("invalid_cmd")):
        return 1
    return rc


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if not args:
        print(
            "Uso: test_runner.py <--run [--cwd PATH] [--json] | --ci [--cwd PATH] [--shard I/N] [--json] | "
            "--print-plan [--repo-root PATH] | --pool-spec SPEC | "
            "--lock-exec --repo NAME --repo-root PATH -- CMD...>",
            file=sys.stderr,
        )
        return 2

    mode = args[0]
    if mode == "--run":
        cwd: str | None = None
        as_json = False
        i = 1
        while i < len(args):
            tok = args[i]
            if tok == "--cwd" and i + 1 < len(args):
                cwd = args[i + 1]
                i += 2
            elif tok.startswith("--cwd="):
                cwd = tok.split("=", 1)[1]
                i += 1
            elif tok == "--json":
                as_json = True
                i += 1
            else:
                print(f"Unknown argument for --run: {tok}", file=sys.stderr)
                return 2
        return _cmd_run_suite(cwd, as_json)

    if mode == "--ci":
        cwd = None
        shard: tuple[int, int] | None = None
        as_json = False
        i = 1
        while i < len(args):
            tok = args[i]
            if tok == "--cwd" and i + 1 < len(args):
                cwd = args[i + 1]
                i += 2
            elif tok.startswith("--cwd="):
                cwd = tok.split("=", 1)[1]
                i += 1
            elif tok == "--shard" and i + 1 < len(args):
                try:
                    shard = _parse_shard_arg(args[i + 1])
                except ValueError as exc:
                    print(str(exc), file=sys.stderr)
                    return 2
                i += 2
            elif tok.startswith("--shard="):
                try:
                    shard = _parse_shard_arg(tok.split("=", 1)[1])
                except ValueError as exc:
                    print(str(exc), file=sys.stderr)
                    return 2
                i += 1
            elif tok == "--json":
                as_json = True
                i += 1
            else:
                print(f"Unknown argument for --ci: {tok}", file=sys.stderr)
                return 2
        return _cmd_ci(cwd, shard, as_json)

    if mode == "--pool-spec":
        if len(args) != 2:
            print(f"{mode} requires exactly 1 JSON path argument", file=sys.stderr)
            return 2
        return _run_pool_from_spec(args[1])

    if mode == "--print-plan":
        repo_root = os.getcwd()
        i = 1
        while i < len(args):
            if args[i] == "--repo-root" and i + 1 < len(args):
                repo_root = args[i + 1]
                i += 2
            elif args[i].startswith("--repo-root="):
                repo_root = args[i].split("=", 1)[1]
                i += 1
            else:
                print(f"Unknown argument for --print-plan: {args[i]}", file=sys.stderr)
                return 2
        try:
            plan = compute_auto_tune_plan(repo_root)
        except RunnerConfigError as exc:
            print(f"RunnerConfigError: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(asdict(plan)))
        return 0

    if mode == "--lock-exec":
        if "--" not in args:
            print("--lock-exec requires '-- <cmd...>'", file=sys.stderr)
            return 2
        sep_idx = args.index("--")
        opts = args[1:sep_idx]
        cmd = args[sep_idx + 1 :]
        if not cmd:
            print("--lock-exec requires a command after '--'", file=sys.stderr)
            return 2
        repo_name = ""
        repo_root = os.getcwd()
        i = 0
        while i < len(opts):
            if opts[i] == "--repo" and i + 1 < len(opts):
                repo_name = opts[i + 1]
                i += 2
            elif opts[i] == "--repo-root" and i + 1 < len(opts):
                repo_root = opts[i + 1]
                i += 2
            else:
                print(f"Unknown argument for --lock-exec: {opts[i]}", file=sys.stderr)
                return 2
        if not repo_name:
            repo_name = os.path.basename(os.path.abspath(repo_root)) or "repo"
        try:
            with acquire_test_queue_lock(repo_name=repo_name, repo_root=repo_root, cmd=" ".join(cmd)) as lock_acq:
                return _run_lock_exec_child(cmd, repo_root, lock_path=lock_acq.lock_path)
        except (QueueSecurityError, QueueTimeoutError) as exc:
            print(f"Queue error: {exc}", file=sys.stderr)
            return 1

    print(f"Unknown mode: {mode}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
