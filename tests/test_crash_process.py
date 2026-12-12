"""Crash tests against a real server process killed with SIGKILL.

These cover what in-process tests cannot: the kernel deadens the process the
instant it is killed, so any partially written block and the durable journal
are exactly what a power cut would leave behind.
"""

from __future__ import annotations

import os
import random
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pytest

from app.engine import BLOCK, Migrator

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = 48
N = 6
M = B - N


def pattern(blocks: int, seed: int = 1) -> bytes:
    rng = random.Random(seed)
    return bytes(rng.getrandbits(8) for _ in range(blocks * BLOCK))


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, data_root: str):
        self.port = free_port()
        self.env = dict(os.environ, RECORDER_DATA=data_root,
                        PYTHONPATH=ROOT_DIR)
        self.proc = None

    def start(self):
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app",
             "--host", "127.0.0.1", "--port", str(self.port),
             "--log-level", "warning"],
            cwd=ROOT_DIR, env=self.env,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.time() + 20
        while time.time() < deadline:
            try:
                urllib.request.urlopen(self.url("/api/config"), timeout=0.5)
                return
            except Exception:
                if self.proc.poll() is not None:
                    raise RuntimeError("server exited early")
                time.sleep(0.05)
        raise RuntimeError("server did not start")

    def url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def kill(self):
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGKILL)
            self.proc.wait(timeout=10)

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.kill()


def req(url: str, method: str = "GET", data: bytes | None = None,
        timeout: float = 20.0):
    r = urllib.request.Request(url, data=data, method=method)
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


@pytest.fixture()
def data_root(tmp_path):
    return str(tmp_path / "data")


def test_sigkill_during_rewrite_rolls_back(data_root):
    server = Server(data_root)
    server.start()
    try:
        orig = pattern(B, seed=101)
        st, body = req(server.url(f"/api/images/img?tail_blocks={N}"),
                       method="PUT", data=orig)
        assert st == 201, body

        block = 5
        replacement = bytes([0x3C]) * BLOCK
        # hard_stop kills the worker process right after 1024 bytes
        try:
            req(server.url(f"/api/images/img/blocks/{block}"
                           f"?fault_bytes=1024&hard_stop=true"),
                method="PUT", data=replacement, timeout=5)
        except Exception:
            pass
        server.proc.wait(timeout=20)
        assert server.proc.returncode is not None

        # restart: the torn rewrite must have been rolled back
        server.start()
        st, body = req(server.url(f"/api/images/img/blocks/{block}"))
        assert st == 200
        assert body == orig[block * BLOCK:(block + 1) * BLOCK]
    finally:
        server.stop()


def test_sigkill_during_migration_then_complete(data_root):
    server = Server(data_root)
    server.start()
    try:
        orig = pattern(B, seed=102)
        st, body = req(server.url(f"/api/images/img?tail_blocks={N}"),
                       method="PUT", data=orig)
        assert st == 201, body

        try:
            req(server.url("/api/images/img/migrate/step"
                           f"?budget={BLOCK * B}&fault_bytes=512&hard_stop=true"),
                method="POST", timeout=5)
        except Exception:
            pass
        server.proc.wait(timeout=20)

        # restart in a fresh process; the batch was never committed
        server.start()
        st, body = req(server.url("/api/images/img"))
        status = __import__("json").loads(body)
        assert status["moved_blocks"] == 0

        mig = Migrator(data_root)  # independent handle on the same files
        for _ in range(100):
            st = mig.migrate_step("img", budget=B * BLOCK)
            if st["complete"]:
                break
        assert st["complete"]
        out = b"".join(mig.stream("img"))
        assert out == b"\0" * (N * BLOCK) + orig[: M * BLOCK]
    finally:
        server.stop()


def test_repeated_kills_do_not_corrupt(data_root):
    """Kill the process at random points of a rewrite and a migration, repeat."""
    orig = pattern(B, seed=103)
    expected = orig
    replacements = {}

    server = Server(data_root)
    server.start()
    try:
        st, body = req(server.url(f"/api/images/img?tail_blocks={N}"),
                       method="PUT", data=orig)
        assert st == 201, body
    finally:
        server.stop()

    rng = random.Random(7)
    for cycle in range(5):
        server = Server(data_root)
        server.start()
        try:
            b = rng.randrange(M)
            frag = bytes([rng.randrange(256)]) * BLOCK
            url = (f"{server.url(f'/api/images/img/blocks/{b}')}"
                   f"?fault_bytes={rng.randrange(1, BLOCK)}")
            try:
                req(url, method="PUT", data=frag, timeout=5)
            except Exception:
                pass
        finally:
            server.kill()

        # the rewrite must be all-or-nothing; it was never confirmed, so old
        mig = Migrator(data_root)
        mig.recover_all()
        got = mig.read_block("img", b)
        old = expected[b * BLOCK:(b + 1) * BLOCK]
        assert got == old, f"cycle {cycle}: block {b} not rolled back"
        # drive a little migration forward, then die again
        mig.migrate_step("img", budget=2 * BLOCK)

    server = Server(data_root)
    server.start()
    try:
        mig = Migrator(data_root)
        for _ in range(100):
            st = mig.migrate_step("img", budget=B * BLOCK)
            if st["complete"]:
                break
        assert st["complete"]
        out = b"".join(mig.stream("img"))
        assert out == b"\0" * (N * BLOCK) + expected[: M * BLOCK]
    finally:
        server.stop()


# ---------------------------------------------------------------------------
# trigger index: SIGKILL during index build and during indexed rewrites
# ---------------------------------------------------------------------------

def _flagged_image(seed: int = 201):
    """A RAW image whose words carry several high-bit trigger runs."""
    import struct
    rng = random.Random(seed)
    samples = M * (BLOCK // 2)
    words = [rng.randrange(0, 0x8000) for _ in range(samples)]
    for start, length in ((10, 4), (BLOCK // 2 - 3, 6), (3 * (BLOCK // 2) + 9, 2)):
        for i in range(start, start + length):
            words[i] |= 0x8000
    data = b"".join(struct.pack("<H", w) for w in words)
    return data + b"\0" * (N * BLOCK)


def _wait_complete(server):
    import json
    req(server.url("/api/images/img/migrate/start"), method="POST")
    for _ in range(200):
        st, body = req(server.url("/api/images/img"))
        if json.loads(body)["complete"]:
            return json.loads(body)
        time.sleep(0.02)
    raise RuntimeError("migration did not complete")


def test_sigkill_during_index_build_zeroes_head_on_restart(data_root):
    image = _flagged_image()
    server = Server(data_root)
    server.start()
    try:
        st, body = req(server.url(f"/api/images/img?tail_blocks={N}"),
                       method="PUT", data=image)
        assert st == 201, body
        _wait_complete(server)

        # kill the process halfway through writing the index header
        try:
            req(server.url("/api/images/img/index/build"
                           "?fault_bytes=777&hard_stop=true"),
                method="POST", timeout=5)
        except Exception:
            pass
        server.proc.wait(timeout=20)
        assert server.proc.returncode is not None

        server.start()
        import json
        st, body = req(server.url("/api/images/img"))
        status = json.loads(body)
        assert status["indexed"] is False
        assert status["index_building"] is False

        # the reserved head is back to all zeros; a fresh build then succeeds
        mig = Migrator(data_root)
        head = open(mig.image_path("img"), "rb").read(N * BLOCK)
        assert head == b"\0" * (N * BLOCK)
        st = mig.build_index("img")
        assert st["indexed"] is True and st["trigger_total"] >= 1
    finally:
        server.stop()


def test_sigkill_during_indexed_rewrite_rolls_back_data_and_index(data_root):
    image = _flagged_image(202)
    server = Server(data_root)
    server.start()
    try:
        st, body = req(server.url(f"/api/images/img?tail_blocks={N}"),
                       method="PUT", data=image)
        assert st == 201, body
        _wait_complete(server)
        st, body = req(server.url("/api/images/img/index/build"),
                       method="POST")
        assert st == 200, body
        import json
        total_before = json.loads(body)["trigger_total"]

        block = 2
        replacement = bytes([0x55]) * BLOCK
        for target in ("data", "index"):
            try:
                req(server.url(f"/api/images/img/blocks/{block}"
                               f"?fault_bytes=1500&fault_target={target}"
                               "&hard_stop=true"),
                    method="PUT", data=replacement, timeout=5)
            except Exception:
                pass
            server.proc.wait(timeout=20)
            assert server.proc.returncode is not None
            server.start()

            # after recovery both the data block and the trigger total match
            # the pre-edit state
            st, body = req(server.url("/api/images/img"))
            assert json.loads(body)["trigger_total"] == total_before
            st, body = req(server.url(f"/api/images/img/blocks/{block}"))
            assert st == 200
            assert body == image[block * BLOCK:(block + 1) * BLOCK]
    finally:
        server.stop()


def test_confirmed_indexed_rewrite_survives_sigkill_cycle(data_root):
    image = _flagged_image(203)
    server = Server(data_root)
    server.start()
    try:
        st, _ = req(server.url(f"/api/images/img?tail_blocks={N}"),
                    method="PUT", data=image)
        assert st == 201
        _wait_complete(server)
        assert req(server.url("/api/images/img/index/build"),
                   method="POST")[0] == 200

        block = 1
        replacement = bytes([0x7E]) * BLOCK
        st, body = req(server.url(f"/api/images/img/blocks/{block}"),
                       method="PUT", data=replacement)
        assert st == 200, body
        import json
        total = json.loads(body)["trigger_total"]

        # an unrelated hard kill must not lose the confirmed rewrite or its
        # committed index update (the journal was already durably removed)
        server.kill()
        server.start()

        st, body = req(server.url(f"/api/images/img/blocks/{block}"))
        assert body == replacement
        st, body = req(server.url("/api/images/img"))
        assert json.loads(body)["trigger_total"] == total
        assert json.loads(body)["indexed"] is True
    finally:
        server.stop()
