"""Pre-warmed Copy-On-Write POSIX fork-server pool and sharded atomic disk eval cache.

Each persistent worker server is launched with `candidate_env()` (no API keys or
proxies) and stays strictly single-threaded so `os.fork()` is POSIX-safe. Heavy
imports and immutable task datasets are loaded once in the server; each candidate
runs in an isolated forked child with its own process group (`os.setsid()`),
hard wall-clock timeout (`SIGKILL` to the child pgrp), and optional `RLIMIT_AS`.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import select
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from collections import OrderedDict
from pathlib import Path
from typing import Any

from swarm_diversity.swarm import candidate_env

EVAL_CACHE_ROOT = Path(os.environ.get("SWARM_EVAL_CACHE", "/tmp/bmk_cache/eval_cache"))
_SHM_DIR = Path("/dev/shm")


def fast_temp_dir(subdir: str = "swarm_tmp") -> Path | None:
    """Prefer RAM-backed `/dev/shm` when writable to avoid disk metadata stalls."""
    if _SHM_DIR.is_dir() and os.access(_SHM_DIR, os.W_OK | os.X_OK):
        p = _SHM_DIR / subdir
        try:
            p.mkdir(parents=True, exist_ok=True)
            return p
        except OSError:
            return None
    return None


class DiskEvalCache:
    """256-bucket sharded atomic JSON disk cache for deterministic evaluations."""

    def __init__(self, namespace: str, root: Path | None = None) -> None:
        self.base = (root or EVAL_CACHE_ROOT) / namespace

    def _path(self, key: str) -> Path:
        h = hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]
        return self.base / h[:2] / f"{h}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        if os.environ.get("SWARM_DISABLE_DISK_CACHE") == "1":
            return None
        p = self._path(key)
        try:
            value = json.loads(p.read_bytes())
            return value if isinstance(value, dict) else None
        except (OSError, ValueError):
            return None

    def put(self, key: str, value: dict[str, Any]) -> None:
        if os.environ.get("SWARM_DISABLE_DISK_CACHE") == "1":
            return
        p = self._path(key)
        tmp = None
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="wb", dir=p.parent, delete=False) as tf:
                tmp = Path(tf.name)
                tf.write(json.dumps(value, separators=(",", ":")).encode("utf-8"))
            os.replace(tmp, p)
        except OSError:
            if tmp is not None:
                tmp.unlink(missing_ok=True)


_SERVER_BOOT = r'''
import json, os, resource, select, signal, struct, sys, time, traceback

req_fd = os.dup(0)
rep_fd = os.dup(1)
devnull = os.open(os.devnull, os.O_RDWR)
os.dup2(devnull, 0)
os.dup2(devnull, 1)
os.dup2(devnull, 2)
os.close(devnull)

def _read_exact(fd, n):
    chunks = []
    rem = n
    while rem > 0:
        b = os.read(fd, rem)
        if not b:
            return None
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)

def _read_msg(fd):
    hdr = _read_exact(fd, 4)
    if hdr is None:
        return None
    (size,) = struct.unpack("!I", hdr)
    body = _read_exact(fd, size)
    if body is None:
        return None
    return json.loads(body.decode("utf-8"))

def _write_all(fd, data):
    view = memoryview(data)
    sent = 0
    while sent < len(view):
        n = os.write(fd, view[sent:])
        if n <= 0:
            raise BrokenPipeError("short write")
        sent += n

def _write_msg(fd, obj):
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    _write_all(fd, struct.pack("!I", len(raw)) + raw)

def _kill_reap(pid):
    try:
        os.killpg(pid, signal.SIGKILL)
    except OSError:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    for _ in range(50):
        try:
            wp, status = os.waitpid(pid, os.WNOHANG)
            if wp == pid:
                return status
        except ChildProcessError:
            return 0
        time.sleep(0.01)
    try:
        _, status = os.waitpid(pid, 0)
        return status
    except ChildProcessError:
        return 0

boot = _read_msg(req_fd)
if not boot:
    os._exit(0)

ns = {"__name__": "__fork_worker__", "os": os, "sys": sys}
try:
    exec(boot["init_code"], ns)
    init_fn = ns.get("init_server")
    ctx = init_fn(boot.get("init_args") or {}) if callable(init_fn) else {}
    handle_fn = ns["handle_request"]
except Exception:
    _write_msg(rep_fd, {"ok": False, "error": traceback.format_exc()[-1200:]})
    os._exit(1)

_write_msg(rep_fd, {"ok": True})

while True:
    req = _read_msg(req_fd)
    if req is None:
        break
    timeout = float(req.get("timeout", 30.0))
    mem_limit = req.get("mem_limit_bytes")
    payload = req["payload"]
    res_r, res_w = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            os.close(req_fd)
            os.close(rep_fd)
            os.close(res_r)
            os.setsid()
            if mem_limit:
                ml = int(mem_limit)
                try:
                    resource.setrlimit(resource.RLIMIT_AS, (ml, ml))
                except Exception:
                    pass
            out = handle_fn(payload, ctx)
            raw = json.dumps({"ok": True, "result": out}, separators=(",", ":")).encode("utf-8")
        except Exception:
            raw = json.dumps({"ok": False, "error": traceback.format_exc()[-1200:]}, separators=(",", ":")).encode("utf-8")
        try:
            _write_all(res_w, raw)
        except Exception:
            pass
        # Let exit close the pipe. A separate close wakes the parent before
        # the child exits and forces a timed wait on every evaluation.
        os._exit(0)

    os.close(res_w)
    deadline = time.monotonic() + timeout
    buf = []
    timed_out = False
    while True:
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            timed_out = True
            break
        rlist, _, _ = select.select([res_r], [], [], min(rem, 0.25))
        if rlist:
            chunk = os.read(res_r, 65536)
            if not chunk:
                break
            buf.append(chunk)
    os.close(res_r)

    if timed_out:
        _kill_reap(pid)
        _write_msg(rep_fd, {"ok": False, "timeout": True, "error": f"Timeout (>{timeout:.0f}s)"})
        continue

    # EOF normally means the child is exiting. Clean up any descendants
    # still in its session before the PID can be recycled.
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    _, status = os.waitpid(pid, 0)

    raw_bytes = b"".join(buf)
    if not raw_bytes:
        rc = os.waitstatus_to_exitcode(status) if hasattr(os, "waitstatus_to_exitcode") else status
        _write_msg(rep_fd, {"ok": False, "crashed": True, "returncode": rc, "error": f"Worker crashed (rc={rc})"})
        continue
    try:
        parsed = json.loads(raw_bytes.decode("utf-8"))
        _write_msg(rep_fd, parsed)
    except Exception as exc:
        _write_msg(rep_fd, {"ok": False, "crashed": True, "error": f"Bad worker JSON: {exc}"})
'''


def _write_exact_fd(fd: int, data: bytes) -> None:
    view = memoryview(data)
    sent = 0
    while sent < len(view):
        n = os.write(fd, view[sent:])
        if n <= 0:
            raise BrokenPipeError("short write to fork server")
        sent += n


def _read_exact_fd_timeout(fd: int, n: int, deadline: float) -> bytes:
    chunks: list[bytes] = []
    rem = n
    while rem > 0:
        wait = deadline - time.monotonic()
        if wait <= 0:
            raise TimeoutError("fork server reply timeout")
        rlist, _, _ = select.select([fd], [], [], min(wait, 0.5))
        if not rlist:
            continue
        b = os.read(fd, rem)
        if not b:
            raise EOFError("fork server exited unexpectedly")
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


class _ForkServer:
    def __init__(self, init_code: str, init_args: dict[str, Any], boot_timeout: float = 45.0) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, "-u", "-c", _SERVER_BOOT],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=candidate_env(),
            start_new_session=True,
            close_fds=True,
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.req_fd = self.proc.stdin.fileno()
        self.rep_fd = self.proc.stdout.fileno()
        self.alive = True
        try:
            self._send({"init_code": init_code, "init_args": init_args})
            ack = self._recv(boot_timeout)
            if not ack.get("ok"):
                raise RuntimeError(f"Fork server boot failed: {ack.get('error', 'unknown')}")
        except Exception:
            self.close()
            raise

    def _send(self, obj: dict[str, Any]) -> None:
        raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        _write_exact_fd(self.req_fd, struct.pack("!I", len(raw)) + raw)

    def _recv(self, timeout: float) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        hdr = _read_exact_fd_timeout(self.rep_fd, 4, deadline)
        (size,) = struct.unpack("!I", hdr)
        body = _read_exact_fd_timeout(self.rep_fd, size, deadline)
        return json.loads(body.decode("utf-8"))

    def call(self, payload: dict[str, Any], timeout: float, mem_limit_bytes: int | None = None) -> dict[str, Any]:
        self._send({"payload": payload, "timeout": float(timeout), "mem_limit_bytes": mem_limit_bytes})
        return self._recv(timeout + 8.0)

    def close(self) -> None:
        if not self.alive:
            return
        self.alive = False
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except OSError:
            try:
                self.proc.kill()
            except OSError:
                pass
        for stream in (self.proc.stdin, self.proc.stdout):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
        try:
            self.proc.wait(timeout=2.0)
        except Exception:
            pass


_ALL_POOLS: weakref.WeakSet = weakref.WeakSet()


class ForkWorkerPool:
    """Thread-safe pool of warm single-threaded fork-servers keyed by `(worker_key)`."""

    def __init__(self, max_total_servers: int = 24) -> None:
        self._lock = threading.Condition()
        self._idle: OrderedDict[tuple[Any, ...], list[_ForkServer]] = OrderedDict()
        self._total = 0
        self._max_total = max(1, int(max_total_servers))
        _ALL_POOLS.add(self)

    @staticmethod
    def enabled() -> bool:
        return hasattr(os, "fork") and os.environ.get("SWARM_DISABLE_FORK_EVAL") != "1"

    def _evict_one_locked(self) -> None:
        for k, servers in list(self._idle.items()):
            if servers:
                srv = servers.pop(0)
                self._total -= 1
                if not servers:
                    del self._idle[k]
                srv.close()
                return

    def _acquire(self, key: tuple[Any, ...], init_code: str, init_args: dict[str, Any]) -> _ForkServer:
        with self._lock:
            # Count servers still booting or evaluating, not only idle ones.
            while self._total >= self._max_total and not self._idle:
                self._lock.wait()
            servers = self._idle.get(key)
            while servers:
                srv = servers.pop()
                if srv.alive and srv.proc.poll() is None:
                    self._idle.move_to_end(key)
                    if not servers:
                        del self._idle[key]
                    return srv
                self._total -= 1
                srv.close()
            if key in self._idle and not self._idle[key]:
                del self._idle[key]
            while self._total >= self._max_total and self._idle:
                self._evict_one_locked()
            self._total += 1
        try:
            return _ForkServer(init_code, init_args)
        except Exception:
            with self._lock:
                self._total -= 1
                self._lock.notify()
            raise

    def _release(self, key: tuple[Any, ...], srv: _ForkServer, healthy: bool) -> None:
        if not healthy or not srv.alive or srv.proc.poll() is not None:
            srv.close()
            with self._lock:
                self._total -= 1
                self._lock.notify()
            return
        with self._lock:
            self._idle.setdefault(key, []).append(srv)
            self._idle.move_to_end(key)
            self._lock.notify()

    def evaluate(
        self,
        key: tuple[Any, ...],
        init_code: str,
        init_args: dict[str, Any],
        payload: dict[str, Any],
        timeout: float,
        mem_limit_bytes: int | None = None,
    ) -> dict[str, Any]:
        for attempt in range(2):
            srv = self._acquire(key, init_code, init_args)
            healthy = False
            try:
                resp = srv.call(payload, timeout=timeout, mem_limit_bytes=mem_limit_bytes)
                healthy = True
                return resp
            except (BrokenPipeError, EOFError, OSError, TimeoutError) as exc:
                if attempt == 0:
                    continue
                return {"ok": False, "crashed": True, "error": f"Fork server error: {exc}"}
            finally:
                self._release(key, srv, healthy)
        return {"ok": False, "crashed": True, "error": "Fork server failed after retry"}

    def shutdown(self) -> None:
        with self._lock:
            for servers in self._idle.values():
                for srv in servers:
                    srv.close()
                self._total -= len(servers)
            self._idle.clear()
            self._lock.notify_all()


def shutdown_all_pools() -> None:
    for pool in list(_ALL_POOLS):
        pool.shutdown()


atexit.register(shutdown_all_pools)
