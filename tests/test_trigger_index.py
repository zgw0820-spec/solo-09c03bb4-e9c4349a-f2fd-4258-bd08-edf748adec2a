"""Tests for the volume-head trigger index, locating and crash-safe rewrites."""

from __future__ import annotations

import os
import random
import shutil
import struct
import tempfile
import threading

import pytest
from fastapi.testclient import TestClient

from app import records
from app.engine import (AUX_LIMIT, BLOCK, EngineError, ForcedStop, Migrator,
                        SAMPLES_PER_BLOCK)
from app.main import create_app

B = 64
N = 8
M = B - N
HIGH = 0x8000


# ---------------------------------------------------------------------------
# fixture images
# ---------------------------------------------------------------------------

def make_image(words: list[int], n: int = N) -> bytes:
    """words -> RAW image of M data blocks plus N zero tail blocks."""
    data = b"".join(struct.pack("<H", w & 0xFFFF) for w in words)
    m = len(words) // SAMPLES_PER_BLOCK
    assert len(data) == m * BLOCK
    return data + b"\0" * (n * BLOCK)


def trigger_starts(words: list[int]) -> list[int]:
    """Brute-force global sample indices where trigger runs start."""
    out = []
    prev = 0
    for i, w in enumerate(words):
        flag = (w >> 15) & 1
        if flag and not prev:
            out.append(i)
        prev = flag
    return out


@pytest.fixture()
def words():
    rng = random.Random(99)
    ws = [rng.randrange(0, HIGH) for _ in range(M * SAMPLES_PER_BLOCK)]
    # in-block run
    for i in range(10, 14):
        ws[i] |= HIGH
    # run spanning blocks 1 -> 2
    base = SAMPLES_PER_BLOCK
    for i in range(base - 3, base + 2):
        ws[i] |= HIGH
    # run spanning blocks 4 -> 5 -> 6
    base = 5 * SAMPLES_PER_BLOCK
    for i in range(base - 4, base + 5):
        ws[i] |= HIGH
    # single-sample trigger in the last block
    ws[M * SAMPLES_PER_BLOCK - 50] |= HIGH
    return ws


@pytest.fixture()
def root():
    d = tempfile.mkdtemp(prefix="recorder-idx-")
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture()
def mig(root):
    return Migrator(root)


def import_and_migrate(mig: Migrator, image_id: str, image: bytes,
                       n: int = N) -> dict:
    path = mig.begin_import(image_id)
    with open(path, "wb") as fh:
        fh.write(image)
    blocks = len(image) // BLOCK
    mig.finish_import(image_id, blocks, n, len(image))
    for _ in range(1000):
        st = mig.migrate_step(image_id, budget=blocks * BLOCK)
        if st["complete"]:
            return st
    raise AssertionError("migration did not finish")


def build(mig: Migrator, image_id: str = "img") -> dict:
    return mig.build_index(image_id)


# ---------------------------------------------------------------------------
# index build and locating
# ---------------------------------------------------------------------------

def test_index_matches_brute_force(mig, words):
    import_and_migrate(mig, "img", make_image(words))
    st = build(mig)
    expected = trigger_starts(words)
    assert st["indexed"] is True
    assert st["trigger_total"] == len(expected)
    assert st["index_blocks"] <= N


def test_locate_every_trigger_points_at_first_sample(mig, words):
    import_and_migrate(mig, "img", make_image(words))
    build(mig)
    expected = trigger_starts(words)
    for t, global_sample in enumerate(expected, start=1):
        r = mig.locate_trigger("img", t)
        blk, samp = divmod(global_sample, SAMPLES_PER_BLOCK)
        assert r["found"] is True
        assert r["block"] == blk
        assert r["sample"] == samp
        assert r["ordinal"] == t
        # the located word really carries the trigger flag
        assert r["word"] & HIGH
        # returned block content equals the live data block
        assert bytes.fromhex(r["block_hex"]) == mig.read_block("img", blk)


def test_locate_spanning_run_is_counted_once(mig, words):
    import_and_migrate(mig, "img", make_image(words))
    build(mig)
    expected = trigger_starts(words)
    # the run crossing blocks 1->2 starts at the last samples of block 1
    span_start = SAMPLES_PER_BLOCK - 3
    assert span_start in expected
    t = expected.index(span_start) + 1
    r = mig.locate_trigger("img", t)
    assert (r["block"], r["sample"]) == (0, span_start)
    # block 1 holds no trigger start of its own; its first sample continues
    # the run started in block 0 (verified via the cont bit in the index)
    import os
    from app import records
    fd = os.open(mig.image_path("img"), os.O_RDONLY)
    try:
        off, mask = records.cont_bit(M, 1)
        assert os.pread(fd, 1, off)[0] & mask
        (c1,) = struct.unpack("<I", os.pread(fd, 4, records.cnt_offset(1)))
        assert c1 == 0
    finally:
        os.close(fd)
    # the next trigger after the spanning run is the one starting in block 4
    r_next = mig.locate_trigger("img", t + 1)
    assert r_next["block"] == 4


def test_ordinal_zero_rejected(mig, words):
    import_and_migrate(mig, "img", make_image(words))
    build(mig)
    with pytest.raises(EngineError) as ei:
        mig.locate_trigger("img", 0)
    assert ei.value.status == 400


def test_missing_ordinal_returns_total_without_data_read(mig, words, monkeypatch):
    import_and_migrate(mig, "img", make_image(words))
    build(mig)
    total = len(trigger_starts(words))
    image_path = mig.image_path("img")

    real_pread = os.pread
    data_reads = []

    def spying_pread(fd, n, off):
        # data area starts at slot N
        if off >= N * BLOCK:
            data_reads.append(off)
        return real_pread(fd, n, off)

    monkeypatch.setattr(os, "pread", spying_pread)
    r = mig.locate_trigger("img", total + 1)
    assert r["found"] is False
    assert r["trigger_total"] == total
    assert r["block"] is None and r["sample"] is None
    assert data_reads == [], "no data block may be read for an unknown ordinal"


def test_locate_requires_index(mig, words):
    import_and_migrate(mig, "img", make_image(words))
    with pytest.raises(EngineError) as ei:
        mig.locate_trigger("img", 1)
    assert ei.value.code == "no_index" and ei.value.status == 409


def test_build_requires_completed_migration(mig, words):
    path = mig.begin_import("img")
    with open(path, "wb") as fh:
        fh.write(make_image(words))
    mig.finish_import("img", B, N, B * BLOCK)
    mig.migrate_step("img", budget=2 * BLOCK)
    with pytest.raises(EngineError) as ei:
        mig.build_index("img")
    assert ei.value.status == 409


def test_build_twice_rejected(mig, words):
    import_and_migrate(mig, "img", make_image(words))
    build(mig)
    with pytest.raises(EngineError) as ei:
        build(mig)
    assert ei.value.status == 409


def test_unindexed_head_is_all_zero(mig, words):
    import_and_migrate(mig, "img", make_image(words))
    fd = os.open(mig.image_path("img"), os.O_RDONLY)
    try:
        head = os.pread(fd, N * BLOCK, 0)
    finally:
        os.close(fd)
    assert head == b"\0" * (N * BLOCK)
    assert mig.status("img")["indexed"] is False


def test_index_fits_under_512x_contract(root):
    # M = 512 * N boundary: index must fit inside N head blocks
    n = 2
    m = 512 * n
    b = m + n
    image = b"\0" * (b * BLOCK)
    mig = Migrator(root)
    import_and_migrate(mig, "edge", image, n=n)
    st = mig.build_index("edge")
    assert st["indexed"] is True
    assert st["index_blocks"] <= n


def test_import_rejects_when_index_cannot_fit(root):
    n = 1
    m = 513                       # > 512 * N
    image = b"\0" * ((m + n) * BLOCK)
    mig = Migrator(root)
    path = mig.begin_import("fat")
    with open(path, "wb") as fh:
        fh.write(image)
    with pytest.raises(EngineError) as ei:
        mig.finish_import("fat", m + n, n, len(image))
    assert ei.value.code == "index_overflow" and ei.value.status == 422
    assert not mig.exists("fat")


# ---------------------------------------------------------------------------
# rewrite renumbers triggers and updates the index atomically
# ---------------------------------------------------------------------------

def test_rewrite_renumbers_and_locate_follows(mig, words):
    import_and_migrate(mig, "img", make_image(words))
    build(mig)

    # rewrite block 0 to contain exactly two fresh trigger runs; its last
    # sample is 0, so block 1's continuation is cleared and any flag-1 opening
    # sample there becomes a fresh start (the successor cnt/cont delta).
    new_words = [0] * SAMPLES_PER_BLOCK
    new_words[5] |= HIGH
    new_words[6] |= HIGH          # same run as sample 5
    new_words[100] |= HIGH
    new_block = b"".join(struct.pack("<H", w) for w in new_words)
    mig.write_block("img", 0, new_block)

    # ground truth: rebuild the whole word list and brute-force the starts
    rebuilt = list(new_words) + words[SAMPLES_PER_BLOCK:]
    new_expected = trigger_starts(rebuilt)
    st = mig.status("img")
    assert st["trigger_total"] == len(new_expected)
    for t, gs in enumerate(new_expected, start=1):
        r = mig.locate_trigger("img", t)
        blk, samp = divmod(gs, SAMPLES_PER_BLOCK)
        assert (r["block"], r["sample"]) == (blk, samp), (t, r)
    # the renamed first trigger is the run at sample 5
    assert (mig.locate_trigger("img", 1)["block"],
            mig.locate_trigger("img", 1)["sample"]) == (0, 5)


def test_rewrite_changing_cont_bit_of_next_block(root):
    # self-contained image: one run spans blocks 0 -> 1 (flag 1 at the tail of
    # block 0 and the head of block 1), plus an isolated run inside block 2.
    n = 2
    m = 4
    ws = [0] * (m * SAMPLES_PER_BLOCK)
    for i in range(SAMPLES_PER_BLOCK - 3, SAMPLES_PER_BLOCK + 2):
        ws[i] |= HIGH                                   # spanning run
    ws[2 * SAMPLES_PER_BLOCK + 9] |= HIGH                # isolated trigger
    image = make_image(ws, n=n)
    mig = Migrator(root)
    import_and_migrate(mig, "img", image, n=n)
    mig.build_index("img")

    fd = os.open(mig.image_path("img"), os.O_RDONLY)
    try:
        off1, mask1 = records.cont_bit(m, 1)
        assert os.pread(fd, 1, off1)[0] & mask1         # block 1 continues
        (c0,) = struct.unpack("<I", os.pread(fd, 4, records.cnt_offset(0)))
        (c1,) = struct.unpack("<I", os.pread(fd, 4, records.cnt_offset(1)))
        assert (c0, c1) == (1, 0)
    finally:
        os.close(fd)
    assert mig.status("img")["trigger_total"] == 2

    # rewrite block 0 with all-zero flags: predecessor of block 1 is now 0,
    # so block 1's opening flag-1 samples become a fresh trigger start and its
    # continuation bit must clear
    mig.write_block("img", 0, b"\0" * BLOCK)
    fd = os.open(mig.image_path("img"), os.O_RDONLY)
    try:
        off1, mask1 = records.cont_bit(m, 1)
        assert not (os.pread(fd, 1, off1)[0] & mask1)
        (c0,) = struct.unpack("<I", os.pread(fd, 4, records.cnt_offset(0)))
        (c1,) = struct.unpack("<I", os.pread(fd, 4, records.cnt_offset(1)))
        assert (c0, c1) == (0, 1)
        summed = sum(struct.unpack(
            "<I", os.pread(fd, 4, records.cnt_offset(b)))[0]
            for b in range(m))
    finally:
        os.close(fd)
    assert mig.status("img")["trigger_total"] == summed == 2

    # the relocated first trigger now starts at block 1 sample 0
    r = mig.locate_trigger("img", 1)
    assert (r["block"], r["sample"]) == (1, 0)
    r = mig.locate_trigger("img", 2)
    assert (r["block"], r["sample"]) == (2, 9)


def test_half_data_write_rolls_back_block_and_index(mig, words, root):
    import_and_migrate(mig, "img", make_image(words))
    build(mig)
    total_before = mig.status("img")["trigger_total"]
    target = 2
    new_block = bytes([0x7E]) * BLOCK

    with pytest.raises(ForcedStop):
        mig.write_block("img", target, new_block, fault_after_bytes=1234)
    assert records.read_journal(mig.journal_path("img")) is not None

    # restart in a fresh process-equivalent object
    mig2 = Migrator(root)
    mig2.recover_all()
    assert mig2.status("img")["trigger_total"] == total_before
    assert mig2.status("img")["indexed"] is True
    # data block fully restored
    assert mig2.read_block("img", target) == make_image(words)[
        target * BLOCK:(target + 1) * BLOCK]
    # index still consistent: every ordinal locates correctly
    expected = trigger_starts(words)
    for t, gs in enumerate(expected, start=1):
        r = mig2.locate_trigger("img", t)
        blk, samp = divmod(gs, SAMPLES_PER_BLOCK)
        assert (r["block"], r["sample"]) == (blk, samp)


def test_half_index_write_rolls_back(mig, words, root):
    import_and_migrate(mig, "img", make_image(words))
    build(mig)
    total_before = mig.status("img")["trigger_total"]
    target = 3
    new_block = bytes([0x33]) * BLOCK

    with pytest.raises(ForcedStop):
        mig.write_block("img", target, new_block, fault_after_bytes=777,
                        fault_target="index")

    mig2 = Migrator(root)
    mig2.recover_all()
    st = mig2.status("img")
    assert st["indexed"] and st["trigger_total"] == total_before
    # with an index-target fault the data block was never touched
    assert mig2.read_block("img", target) == make_image(words)[
        target * BLOCK:(target + 1) * BLOCK]


def test_confirmed_rewrite_survives_restart(mig, words, root):
    import_and_migrate(mig, "img", make_image(words))
    build(mig)
    target = 4
    new_block = bytes([0x9D]) * BLOCK
    mig.write_block("img", target, new_block)

    mig2 = Migrator(root)
    mig2.recover_all()
    assert mig2.read_block("img", target) == new_block
    assert records.read_journal(mig2.journal_path("img")) is None
    # the index remains internally consistent after the restart
    total = mig2.status("img")["trigger_total"]
    for t in range(1, total + 1):
        r = mig2.locate_trigger("img", t)
        assert r["found"]


def test_repeated_restarts_keep_index_consistent(mig, words, root):
    import_and_migrate(mig, "img", make_image(words))
    build(mig)
    rng = random.Random(7)
    for cycle in range(6):
        b = rng.randrange(M)
        frag = bytes([rng.randrange(256)]) * BLOCK
        with pytest.raises(ForcedStop):
            mig.write_block("img", b, frag,
                            fault_after_bytes=rng.randrange(1, BLOCK),
                            fault_target=rng.choice(["data", "index"]))
        mig = Migrator(root)
        mig.recover_all()
        # after every rollback the image content must equal the original bytes
        assert mig.read_block("img", b) == make_image(words)[
            b * BLOCK:(b + 1) * BLOCK]
    total = mig.status("img")["trigger_total"]
    assert total == len(trigger_starts(words))
    for t, gs in enumerate(trigger_starts(words), start=1):
        r = mig.locate_trigger("img", t)
        blk, samp = divmod(gs, SAMPLES_PER_BLOCK)
        assert (r["block"], r["sample"]) == (blk, samp)


# ---------------------------------------------------------------------------
# index build crash atomicity
# ---------------------------------------------------------------------------

def test_torn_index_build_leaves_zero_head(mig, words, root):
    import_and_migrate(mig, "img", make_image(words))
    with pytest.raises(ForcedStop):
        mig.build_index("img", fault_after_bytes=1000)
    # the open-build marker is durably on disk before any status call (which
    # would itself trigger recovery)
    assert records.read_progress(mig.progress_path("img")).index_building

    mig2 = Migrator(root)
    mig2.recover_all()
    st = mig2.status("img")
    assert st["indexed"] is False and st["index_building"] is False
    fd = os.open(mig2.image_path("img"), os.O_RDONLY)
    try:
        assert os.pread(fd, N * BLOCK, 0) == b"\0" * (N * BLOCK)
    finally:
        os.close(fd)

    # rebuilding after the rollback works and yields the correct index
    st = mig2.build_index("img")
    assert st["trigger_total"] == len(trigger_starts(words))


def test_index_build_survives_in_recover_all_on_boot(mig, words, root):
    import_and_migrate(mig, "img", make_image(words))
    with pytest.raises(ForcedStop):
        mig.build_index("img", fault_after_bytes=512)
    mig2 = Migrator(root)
    mig2.recover_all()
    assert mig2.status("img")["indexed"] is False
    mig2.build_index("img")
    assert mig2.status("img")["indexed"] is True


# ---------------------------------------------------------------------------
# download preserves the index
# ---------------------------------------------------------------------------

def test_download_preserves_index_and_stays_equal_length(mig, words):
    import_and_migrate(mig, "img", make_image(words))
    build(mig)
    out = b"".join(mig.stream("img"))
    assert len(out) == B * BLOCK
    # the head of the downloaded image still carries a valid index
    hdr = records.unpack_header(out[:BLOCK])
    assert hdr is not None and hdr["total"] == len(trigger_starts(words))
    # data area unchanged
    assert out[N * BLOCK:B * BLOCK] == make_image(words)[:M * BLOCK]


def test_download_without_index_has_zero_head(mig, words):
    import_and_migrate(mig, "img", make_image(words))
    out = b"".join(mig.stream("img"))
    assert len(out) == B * BLOCK
    assert out[:N * BLOCK] == b"\0" * (N * BLOCK)


# ---------------------------------------------------------------------------
# aux space budget
# ---------------------------------------------------------------------------

def test_recovery_touches_only_the_interrupted_data_block(mig, words, root,
                                                          monkeypatch):
    import os as _os
    import_and_migrate(mig, "img", make_image(words))
    mig.build_index("img")
    target = 3
    with pytest.raises(ForcedStop):
        mig.write_block("img", target, bytes([0x44]) * BLOCK,
                        fault_after_bytes=900)

    mig2 = Migrator(root)
    plan = mig2.plan("img")
    data_slots = set(range(plan.N, plan.blocks))
    touched_data_slots: list[int] = []
    real_pwrite = _os.pwrite

    def spying_pwrite(fd, data, off):
        slot = off // BLOCK
        if slot in data_slots:
            touched_data_slots.append(slot)
        return real_pwrite(fd, data, off)

    monkeypatch.setattr(_os, "pwrite", spying_pwrite)
    mig2.recover_all()
    # the only data-area write during recovery is the one interrupted block's
    # live slot; index restorations target head slots (< N), not the data area
    expected_slot = target + plan.N
    assert set(touched_data_slots) == {expected_slot}, touched_data_slots


def test_aux_space_under_budget_with_index_and_open_rewrite(mig, words):
    import_and_migrate(mig, "img", make_image(words))
    build(mig)
    peak = mig.aux_bytes("img")
    with pytest.raises(ForcedStop):
        mig.write_block("img", 1, bytes([1]) * BLOCK, fault_after_bytes=10)
    peak = max(peak, mig.aux_bytes("img"))
    assert peak <= AUX_LIMIT, peak


# ---------------------------------------------------------------------------
# concurrency: ordinal, position and block content from one point in time
# ---------------------------------------------------------------------------

def test_concurrent_locate_against_rewrites_stays_consistent(mig, words):
    import_and_migrate(mig, "img", make_image(words))
    build(mig)
    errors: list[str] = []

    def worker(seed: int):
        rng = random.Random(seed)
        try:
            for _ in range(60):
                # both status and locate take the same per-image lock; the
                # engine guarantees that whatever snapshot locate returns is
                # internally consistent (ordinal bounded, block readable, and
                # the marked sample is a trigger flag inside that snapshot).
                total = mig.status("img")["trigger_total"]
                if total == 0:
                    continue
                t = rng.randrange(1, total + 1)
                r = mig.locate_trigger("img", t)
                if not r["found"]:
                    # only legal when t exceeded the snapshot's own total
                    if t <= r["trigger_total"]:
                        errors.append("found=False for in-range ordinal")
                    continue
                data = bytes.fromhex(r["block_hex"])
                assert len(data) == BLOCK
                s = r["sample"]
                if not (0 <= s < SAMPLES_PER_BLOCK):
                    errors.append("sample out of block range")
                if not 1 <= r["ordinal"] <= r["trigger_total"]:
                    errors.append("ordinal outside snapshot total")
                # block/slot addressing stays valid under concurrent rewrites
                if len(mig.read_block("img", r["block"])) != BLOCK:
                    errors.append("hit block not readable")
        except EngineError as e:
            errors.append(str(e))

    def rewriter():
        rng = random.Random(3)
        for _ in range(10):
            b = rng.randrange(M)
            mig.write_block("img", b, bytes([rng.randrange(256)]) * BLOCK)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    threads.append(threading.Thread(target=rewriter))
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors


# ---------------------------------------------------------------------------
# HTTP layer
# ---------------------------------------------------------------------------

@pytest.fixture()
def client(root):
    app = create_app(root)
    with TestClient(app) as c:
        yield c


def test_http_build_and_locate_flow(client, words):
    image = make_image(words)
    r = client.put("/api/images/img", params={"tail_blocks": N}, content=image)
    assert r.status_code == 201
    client.post("/api/images/img/migrate/start")
    import time
    for _ in range(200):
        if client.get("/api/images/img").json()["complete"]:
            break
        time.sleep(0.02)
    r = client.post("/api/images/img/index/build")
    assert r.status_code == 200 and r.json()["indexed"]

    expected = trigger_starts(words)
    r = client.get("/api/images/img/triggers/1")
    assert r.status_code == 200
    blk, samp = divmod(expected[0], SAMPLES_PER_BLOCK)
    body = r.json()
    assert body["found"] and (body["block"], body["sample"]) == (blk, samp)
    assert len(bytes.fromhex(body["block_hex"])) == BLOCK

    r = client.get(f"/api/images/img/triggers/{len(expected) + 1}")
    assert r.status_code == 200
    body = r.json()
    assert body["found"] is False and body["trigger_total"] == len(expected)

    r = client.get("/api/images/img/triggers/0")
    assert r.status_code == 400


def test_http_index_fault_and_rewrite_fault(client, words):
    image = make_image(words)
    client.put("/api/images/img", params={"tail_blocks": N}, content=image)
    import time
    client.post("/api/images/img/migrate/start")
    for _ in range(200):
        if client.get("/api/images/img").json()["complete"]:
            break
        time.sleep(0.02)

    r = client.post("/api/images/img/index/build?fault_bytes=512")
    assert r.status_code == 503 and r.json()["stopped"]
    # a fresh request triggers recovery; index must be absent, head zeroed
    assert client.get("/api/images/img").json()["indexed"] is False

    assert client.post("/api/images/img/index/build").status_code == 200
    total = client.get("/api/images/img").json()["trigger_total"]

    r = client.put("/api/images/img/blocks/1?fault_bytes=256&fault_target=index",
                   content=bytes([0x44]) * BLOCK)
    assert r.status_code == 503
    # next request recovers; total unchanged
    assert client.get("/api/images/img").json()["trigger_total"] == total


def test_http_status_exposes_index_fields(client, words):
    image = make_image(words)
    client.put("/api/images/img", params={"tail_blocks": N}, content=image)
    st = client.get("/api/images/img").json()
    assert st["indexed"] is False and st["trigger_total"] is None
    assert st["samples_per_block"] == SAMPLES_PER_BLOCK
