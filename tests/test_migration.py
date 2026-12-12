"""End-to-end tests for the in-place migration engine and HTTP layer."""

from __future__ import annotations

import hashlib
import io
import os
import random
import shutil
import tempfile

import pytest
from fastapi.testclient import TestClient

from app import records
from app.engine import BLOCK, EngineError, ForcedStop, Migrator
from app.main import create_app

B = 64          # total blocks
N = 8           # tail free blocks
M = B - N       # data blocks


def pattern(blocks: int, seed: int = 7) -> bytes:
    rng = random.Random(seed)
    return bytes(rng.getrandbits(8) for _ in range(blocks * BLOCK))


def expected_final(orig: bytes, n: int, m: int) -> bytes:
    """zeros(n) || original[0:m]  (block-wise)."""
    return b"\0" * (n * BLOCK) + orig[: m * BLOCK]


def import_image(mig: Migrator, image_id: str, data: bytes, n: int, blocks: int) -> dict:
    path = mig.begin_import(image_id)
    with open(path, "wb") as fh:
        fh.write(data)
    return mig.finish_import(image_id, blocks, n, len(data))


@pytest.fixture()
def root():
    d = tempfile.mkdtemp(prefix="recorder-test-")
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture()
def mig(root):
    return Migrator(root)


def collect(mig: Migrator, image_id: str) -> bytes:
    return b"".join(mig.stream(image_id))


def drain(mig: Migrator, image_id: str, budget: int = 1 << 20) -> dict:
    """Run steps until done; a single step can only move N blocks."""
    for _ in range(10000):
        st = mig.migrate_step(image_id, budget=budget)
        if st["complete"]:
            return st
    raise AssertionError("migration did not finish")


# ---------------------------------------------------------------------------
# engine
# ---------------------------------------------------------------------------

def test_geometry_and_full_migration(mig):
    orig = pattern(B)
    import_image(mig, "img", orig, N, B)
    st = mig.status("img")
    assert st["blocks"] == B and st["tail_blocks"] == N and st["data_blocks"] == M
    assert st["moved_blocks"] == 0 and not st["complete"]

    final = drain(mig, "img", budget=B * BLOCK)
    assert final["complete"], final
    assert final["moved_blocks"] == M
    assert collect(mig, "img") == expected_final(orig, N, M)


def test_migration_in_small_steps_with_reads(mig):
    orig = pattern(B, seed=11)
    import_image(mig, "img", orig, N, B)
    # move in batches smaller than N, reading every block after each step
    while True:
        st = mig.migrate_step("img", budget=3 * BLOCK)
        for b in (0, 1, M // 2, M - 1):
            got = mig.read_block("img", b)
            assert got == orig[b * BLOCK:(b + 1) * BLOCK], (st["moved_blocks"], b)
        if st["complete"]:
            break
    assert collect(mig, "img") == expected_final(orig, N, M)


def test_restart_resumes_and_keeps_confirmed_progress(mig, root):
    orig = pattern(B, seed=3)
    import_image(mig, "img", orig, N, B)
    mig.migrate_step("img", budget=2 * BLOCK)
    committed = mig.status("img")["moved_blocks"]
    assert committed >= 1

    # simulate a fresh process: drop the object, rebuild over the same root
    del mig
    mig2 = Migrator(root)
    st = mig2.status("img")
    assert st["moved_blocks"] == committed
    drain(mig2, "img", budget=B * BLOCK)
    assert mig2.status("img")["complete"]
    assert collect(mig2, "img") == expected_final(orig, N, M)


def test_rewrite_before_move_is_visible_after_migration(mig):
    orig = pattern(B, seed=5)
    import_image(mig, "img", orig, N, B)
    target = 3
    new = bytes([0xCD]) * BLOCK
    mig.write_block("img", target, new)
    assert mig.read_block("img", target) == new
    drain(mig, "img", budget=B * BLOCK)
    assert mig.read_block("img", target) == new
    out = collect(mig, "img")
    assert out[N * BLOCK + target * BLOCK: N * BLOCK + (target + 1) * BLOCK] == new
    # untouched neighbours unchanged
    assert out[N * BLOCK + 0: N * BLOCK + BLOCK] == orig[0:BLOCK]


def test_rewrite_after_move_is_visible(mig):
    orig = pattern(B, seed=9)
    import_image(mig, "img", orig, N, B)
    drain(mig, "img", budget=B * BLOCK)
    target = M - 1
    new = bytes([0x5A]) * BLOCK
    mig.write_block("img", target, new)
    assert mig.read_block("img", target) == new
    assert collect(mig, "img")[N * BLOCK + target * BLOCK:
                               N * BLOCK + (target + 1) * BLOCK] == new


def test_rewrite_during_migration_at_frontier(mig):
    orig = pattern(B, seed=13)
    import_image(mig, "img", orig, N, B)
    mig.migrate_step("img", budget=4 * BLOCK)      # only part moved
    st = mig.status("img")
    committed = st["moved_blocks"]
    moved_b = M - committed                         # lowest moved original
    unmoved_b = moved_b - 1
    new_moved = bytes([0x11]) * BLOCK
    new_unmoved = bytes([0x22]) * BLOCK
    mig.write_block("img", moved_b, new_moved)
    mig.write_block("img", unmoved_b, new_unmoved)
    assert mig.read_block("img", moved_b) == new_moved
    assert mig.read_block("img", unmoved_b) == new_unmoved
    while mig.status("img")["moved_blocks"] < M:
        mig.migrate_step("img", budget=B * BLOCK)
    out = collect(mig, "img")
    assert out[N * BLOCK + moved_b * BLOCK:N * BLOCK + (moved_b + 1) * BLOCK] == new_moved
    assert out[N * BLOCK + unmoved_b * BLOCK:N * BLOCK + (unmoved_b + 1) * BLOCK] == new_unmoved


def test_half_write_rewrite_rolls_back_on_restart(mig, root):
    orig = pattern(B, seed=17)
    import_image(mig, "img", orig, N, B)
    target = 4
    new = bytes([0xEF]) * BLOCK
    with pytest.raises(ForcedStop):
        mig.write_block("img", target, new, fault_after_bytes=2048)
    # journal survives -> the bytes on disk are half old, half new
    assert records.read_journal(mig.journal_path("img")) is not None

    del mig
    mig2 = Migrator(root)
    mig2.recover_all()
    assert mig2.read_block("img", target) == orig[target * BLOCK:(target + 1) * BLOCK]
    assert records.read_journal(mig2.journal_path("img")) is None


def test_half_write_migration_step_replays_batch(mig, root):
    orig = pattern(B, seed=19)
    import_image(mig, "img", orig, N, B)
    with pytest.raises(ForcedStop):
        mig.migrate_step("img", budget=B * BLOCK, fault_after_bytes=1024)
    # progress was not committed, so a restart must redo the whole batch
    del mig
    mig2 = Migrator(root)
    assert mig2.status("img")["moved_blocks"] == 0
    drain(mig2, "img", budget=B * BLOCK)
    assert mig2.status("img")["complete"]
    assert collect(mig2, "img") == expected_final(orig, N, M)


def test_repeated_restarts_multiple_times(root):
    orig = pattern(B, seed=23)
    m = Migrator(root)
    import_image(m, "img", orig, N, B)
    for _ in range(6):
        m.migrate_step("img", budget=5 * BLOCK)
        m = Migrator(root)          # restart
        m.recover_all()
    drain(m, "img", budget=B * BLOCK)
    assert m.status("img")["complete"]
    assert collect(m, "img") == expected_final(orig, N, M)


def test_aux_space_stays_under_budget(mig):
    orig = pattern(B, seed=29)
    import_image(mig, "img", orig, N, B)
    peak = 0
    peak = max(peak, mig.aux_bytes("img"))
    mig.migrate_step("img", budget=8 * BLOCK)
    peak = max(peak, mig.aux_bytes("img"))
    mig.write_block("img", 2, bytes([1]) * BLOCK)
    peak = max(peak, mig.aux_bytes("img"))
    assert peak <= 64 * 1024, peak
    assert peak < 6 * 1024, peak


def test_pause_blocks_steps_and_resume_restarts(mig):
    orig = pattern(B, seed=31)
    import_image(mig, "img", orig, N, B)
    mig.pause("img")
    with pytest.raises(EngineError):
        mig.migrate_step("img")
    mig.resume("img")
    for _ in range(20):
        mig.migrate_step("img", budget=B * BLOCK)
        if mig.status("img")["complete"]:
            break
    assert mig.status("img")["complete"]


def test_completion_requires_zeroed_front(mig, root):
    orig = pattern(B, seed=61)
    import_image(mig, "img", orig, N, B)
    drain(mig, "img", budget=B * BLOCK)
    st = mig.status("img")
    assert st["complete"] and st["zeroed"]
    # simulate a crash between the last batch and the zeroing step
    prog = records.read_progress(mig.progress_path("img"))
    records.write_progress(mig.progress_path("img"), prog, prog.next,
                           prog.flags & ~records.FLAG_ZEROED)
    for b in range(N):                    # leave stale data in the front
        fd = os.open(mig.image_path("img"), os.O_RDWR)
        try:
            os.pwrite(fd, b"Z" * BLOCK, b * BLOCK)
        finally:
            os.close(fd)
    m2 = Migrator(root)
    m2.auto_resume()                      # boot path: must finish zeroing
    st = m2.status("img")
    assert st["complete"] and st["zeroed"]
    out = b"".join(m2.stream("img"))
    assert out == expected_final(orig, N, M)


def test_download_requires_complete(mig):
    orig = pattern(B, seed=37)
    import_image(mig, "img", orig, N, B)
    with pytest.raises(EngineError):
        list(mig.stream("img"))


def test_import_rejects_bad_sizes(mig):
    with pytest.raises(EngineError):
        import_image(mig, "bad", b"x" * 100, N, 1)


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

@pytest.fixture()
def client(root):
    app = create_app(root)
    with TestClient(app) as c:
        yield c


def upload(client, image_id: str, data: bytes, n: int):
    return client.put(f"/api/images/{image_id}",
                      params={"tail_blocks": n}, content=data)


def test_http_import_migrate_download(client):
    orig = pattern(B, seed=41)
    r = upload(client, "webimg", orig, N)
    assert r.status_code == 201, r.text
    assert r.json()["data_blocks"] == M

    r = client.post("/api/images/webimg/migrate/start")
    assert r.status_code == 200
    # wait for the background worker
    import time
    for _ in range(200):
        st = client.get("/api/images/webimg").json()
        if st["complete"]:
            break
        time.sleep(0.02)
    assert st["complete"]

    r = client.get("/api/images/webimg/download")
    assert r.status_code == 200
    assert len(r.content) == B * BLOCK
    assert r.content == expected_final(orig, N, M)


def test_http_block_read_write_and_fault(client):
    orig = pattern(B, seed=43)
    upload(client, "webimg", orig, N)
    r = client.get("/api/images/webimg/blocks/0")
    assert r.content == orig[0:BLOCK]
    new = bytes([0x77]) * BLOCK
    r = client.put("/api/images/webimg/blocks/0", content=new)
    assert r.status_code == 200
    assert client.get("/api/images/webimg/blocks/0").content == new
    r = client.put("/api/images/webimg/blocks/1?fault_bytes=1000", content=new)
    assert r.status_code == 503
    assert r.json()["stopped"] is True


def test_http_step_endpoints(client):
    upload(client, "webimg", pattern(B, seed=47), N)
    r = client.post("/api/images/webimg/migrate/step", params={"budget": 4 * BLOCK})
    assert r.status_code == 200
    assert r.json()["moved_blocks"] >= 1
    r = client.post("/api/images/webimg/migrate/pause")
    assert r.json()["paused"] is True
    r = client.post("/api/images/webimg/migrate/step")
    assert r.status_code == 409


def test_http_rejects_bad_upload(client):
    r = client.put("/api/images/x", params={"tail_blocks": 4}, content=b"abc")
    assert r.status_code == 422
    assert client.get("/api/images/x").status_code == 404


def test_http_survives_restart(root):
    orig = pattern(B, seed=53)
    app1 = create_app(root)
    with TestClient(app1) as c1:
        assert upload(c1, "r", orig, N).status_code == 201
        for _ in range(3):
            c1.post("/api/images/r/migrate/step", params={"budget": 4 * BLOCK})
        moved = c1.get("/api/images/r").json()["moved_blocks"]
    app2 = create_app(root)
    with TestClient(app2) as c2:
        st = c2.get("/api/images/r").json()
        assert st["moved_blocks"] == moved
        for _ in range(100):
            if st["complete"]:
                break
            st = c2.post("/api/images/r/migrate/step",
                         params={"budget": B * BLOCK}).json()
        assert st["complete"]
        body = c2.get("/api/images/r/download").content
        assert body == expected_final(orig, N, M)
