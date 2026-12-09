from collections import deque, namedtuple
import os
from pathlib import Path
import tempfile
import threading

import pytest

from heferl import fides_backend
from heferl.fides_backend import FidesContext, GPUCiphertext, io_parent


class FakeStdin:
    def __init__(self, owner):
        self.owner = owner

    def write(self, text):
        self.owner.requests.append(text.rstrip("\n"))

    def flush(self):
        self.owner.respond()

    def close(self):
        pass


class FakeStdout:
    def __init__(self, owner):
        self.owner = owner

    def fileno(self):
        return self.owner.r

    def readline(self):
        return os.read(self.owner.r, 65536).decode().split("\n")[0] + "\n"

    def close(self):
        pass


class FakeProcess:
    """Speaks the worker line protocol; reply is computed from the request."""

    def __init__(self, handler):
        self.r, self.w = os.pipe()
        self.handler, self.requests, self.seen = handler, [], []
        self.stdin, self.stdout = FakeStdin(self), FakeStdout(self)

    def respond(self):
        request = self.requests[-1]
        parts = [p.strip('"') for p in request.split(" ")]
        self.seen.append({p: Path(p).exists() for p in parts if p.startswith("/")})
        os.write(self.w, (self.handler(parts) + "\n").encode())

    def poll(self):
        return None

    def wait(self, timeout=None):
        pass

    def kill(self):
        pass


def make_context(handler):
    ctx = FidesContext.__new__(FidesContext)
    ctx.root = tempfile.TemporaryDirectory(prefix="test-root-")
    ctx.io = tempfile.TemporaryDirectory(prefix="test-io-")
    ctx.process = FakeProcess(handler)
    ctx._lock = threading.Lock()
    ctx._dropped = deque()
    return ctx


class Profiler:
    def __init__(self):
        self.rows = []

    def add(self, name, seconds, **metadata):
        self.rows.append((name, seconds))


def test_import_many_single_request_and_cleanup():
    ctx = make_context(lambda p: "OK 0.5 0.25 7 8 9")
    prof = Profiler()
    out = ctx.import_many([b"a", b"b", b"c"], prof)
    assert [c.handle for c in out] == [7, 8, 9]
    assert len(ctx.process.requests) == 1
    parts = ctx.process.requests[0].split(" ")
    assert parts[0] == "load_prefetched" and parts[1] == '"3"'
    assert all(ctx.process.seen[0].values()) and len(ctx.process.seen[0]) == 3
    assert not list(Path(ctx.io.name).iterdir())
    assert prof.rows == [("native_prefetch_deserialize_work", 0.5), ("gpu_load_ciphertext", 0.25)]
    for c in out:
        c._finalizer.detach()


def test_import_many_error_removes_files():
    ctx = make_context(lambda p: "ERR boom")
    with pytest.raises(RuntimeError):
        ctx.import_many([b"a", b"b"])
    assert not list(Path(ctx.io.name).iterdir())


def test_import_many_length_check_and_empty():
    ctx = make_context(lambda p: "OK 0 0 1")
    with pytest.raises(RuntimeError, match="Invalid prefetched"):
        ctx.import_many([b"a", b"b"])
    assert not list(Path(ctx.io.name).iterdir())
    ctx.process.requests.clear()
    assert ctx.import_many([]) == []
    assert ctx.process.requests == []


def export_handler(parts):
    if parts[0] in ("save", "save_reduced"):
        Path(parts[2]).write_bytes(b"payload")
    return "OK"


def test_export_save_vs_save_reduced():
    ctx = make_context(export_handler)
    ct = GPUCiphertext(ctx, 5)
    ct._finalizer.detach()
    assert ctx.export(ct) == b"payload"
    assert ctx.export(ct, limbs=2) == b"payload"
    assert ctx.export_many([ct, ct], limbs=1) == [b"payload"] * 2
    first, second = ctx.process.requests[:2]
    assert first.startswith('save "5" "') and second.startswith('save_reduced "5" "')
    assert second.endswith('" "2"')
    assert all(r.startswith("save_reduced") for r in ctx.process.requests[2:])
    assert not list(Path(ctx.io.name).iterdir())
    with pytest.raises(ValueError):
        ctx.export(ct, limbs=0)


def test_io_parent_selection(monkeypatch, tmp_path):
    monkeypatch.setenv("FHE_FIDES_TMPDIR", str(tmp_path))
    assert io_parent() == str(tmp_path)
    monkeypatch.delenv("FHE_FIDES_TMPDIR")
    Usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr(os.path, "isdir", lambda p: True)
    monkeypatch.setattr(os, "access", lambda p, m: True)
    monkeypatch.setattr(fides_backend.shutil, "disk_usage",
                        lambda p: Usage(0, 0, 512 * 1024 * 1024))
    assert io_parent() == "/dev/shm"
    monkeypatch.setattr(fides_backend.shutil, "disk_usage",
                        lambda p: Usage(0, 0, 1024))
    assert io_parent() is None
    monkeypatch.setattr(os.path, "isdir", lambda p: False)
    assert io_parent() is None


def test_close_removes_io_directory():
    ctx = make_context(lambda p: "OK")
    io_name = ctx.io.name
    ctx.close()
    assert not Path(io_name).exists()


def test_finalizer_never_writes_to_the_pipe():
    ctx = make_context(lambda p: "OK 4" if p[0] == "mult" else "OK")
    victim = GPUCiphertext(ctx, 11)
    victim._finalizer()
    assert ctx.process.requests == []  # the drop is deferred, not sent
    assert ctx._request("mult", 1, 2) == "4"
    assert ctx.process.requests == ['drop "11"', 'mult "1" "2"']


def test_release_during_a_request_is_sent_after_it():
    ctx = make_context(lambda p: "OK")
    victim = GPUCiphertext(ctx, 21)

    def release_midway(parts):
        victim._finalizer()  # garbage collection firing inside the request
        return "OK"
    ctx.process.handler = release_midway
    ctx._request("sync")
    assert ctx.process.requests == ['sync']
    ctx.process.handler = lambda p: "OK"
    ctx._request("sync")
    assert ctx.process.requests[1:] == ['drop "21"', 'sync']


def test_flush_drops_sends_queued_releases_without_another_request():
    ctx = make_context(lambda p: "OK")
    for handle in (31, 32):
        GPUCiphertext(ctx, handle)._finalizer()
    assert ctx.process.requests == []
    ctx.flush_drops()
    assert ctx.process.requests == ['drop "31"', 'drop "32"']
    ctx.flush_drops()  # nothing queued: no traffic
    assert len(ctx.process.requests) == 2
