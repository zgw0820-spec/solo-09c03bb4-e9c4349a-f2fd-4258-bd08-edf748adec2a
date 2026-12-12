"""Tiny durable auxiliary records.

The device grants only 64 KiB outside the image, so every auxiliary file has
a fixed, small size:

    plan.json   ~150 B   geometry (written last, acts as creation marker)
    progress      64 B   two-slot CRC record: frontier + flags
    journal       64 B   one rewrite journal (exists only while an edit is open)
    wip         4 KiB    pre-image of the data slot being rewritten
    iwip       16 KiB    pre-image of the index blocks touched by an indexed
                         rewrite (absent when no index exists yet)

``progress`` alternates between two 32-byte slots.  A commit pwrites the
inactive slot and fsyncs, so a torn write always leaves the previous record
readable.  A rewrite fsyncs its wip/journal *before* touching the image;
removing the journal (plus a directory fsync) is the commit point.

Volume-head index layout (lives *inside* the image, never outside)
-----------------------------------------------------------------
Index block 0 starts with an :data:`IDX_HDR` header.  It is followed by an
array of uint32 ``cnt[b]`` values (triggers that *start* inside data block
``b``) and a packed bit mask ``cont`` whose bit ``b`` is set when the first
sample of block ``b`` is still inside a trigger run continued from the
previous block.  Trigger ``t`` (1-based) is located with prefix sums over
``cnt``; only the one hit data block is ever read.
"""

from __future__ import annotations

import os
import struct
import zlib

BLOCK = 4096

# -- progress ---------------------------------------------------------------

PROG_MAGIC = b"PRG1"
PROG = struct.Struct("<4sQQB3xI")          # 28 bytes
PROG_BODY = 24
PROG_SLOT = 32
PROGRESS_LEN = PROG_SLOT * 2               # 64 bytes

FLAG_ZEROED = 1 << 0
FLAG_PAUSED = 1 << 1
FLAG_STARTED = 1 << 2
FLAG_INDEX_BUILDING = 1 << 3               # index build open across a crash

# -- journal ----------------------------------------------------------------

J_MAGIC = b"JRN2"
JRN = struct.Struct("<4sQQQIII")          # 40 bytes
JRN_HDR = 32                               # bytes covered by CRC (<4sQQQI)
JOURNAL_LEN = 64

WIP_LEN = BLOCK

# flags carried in journal.flags
JF_INDEXED = 1 << 0                        # the edit also mutates the index

# -- index pre-image (iwip) -------------------------------------------------

IWIP_MAGIC = b"IWP1"
IWIP_HDR = struct.Struct("<4sH6x")         # magic + number of (slot,data) pairs
IWIP_PAIR = struct.Struct("<I")            # index-block slot number
IWIP_MAX_PAIRS = 3
IWIP_LEN = IWIP_HDR.size + IWIP_MAX_PAIRS * (IWIP_PAIR.size + BLOCK)  # <= 16 KiB

# -- volume-head index ------------------------------------------------------

IDX_MAGIC = b"VIDX"
IDX_VERSION = 1
IDX_HDR = struct.Struct("<4sIIQQI")        # 32 bytes; padded with zeros
IDX_HDR_BODY = 28                          # bytes covered by the header CRC
IDX_CNT_OFF = IDX_HDR.size                 # cnt[] follows the header directly
IDX_CONT_OFF_ITEM = 4                      # bytes per cnt entry / per 32 cont bits


class Progress:
    __slots__ = ("seq", "next", "flags")

    def __init__(self, seq: int, nxt: int, flags: int):
        self.seq = seq
        self.next = nxt
        self.flags = flags

    @property
    def paused(self) -> bool:
        return bool(self.flags & FLAG_PAUSED)

    @property
    def zeroed(self) -> bool:
        return bool(self.flags & FLAG_ZEROED)

    @property
    def started(self) -> bool:
        return bool(self.flags & FLAG_STARTED)

    @property
    def index_building(self) -> bool:
        return bool(self.flags & FLAG_INDEX_BUILDING)


def read_progress(path: str, default_next: int = 0) -> Progress:
    try:
        with open(path, "rb") as fh:
            data = fh.read(PROGRESS_LEN)
    except FileNotFoundError:
        return Progress(0, default_next, 0)
    best = None
    for i in range(2):
        chunk = data[i * PROG_SLOT:(i + 1) * PROG_SLOT]
        if len(chunk) < PROG.size:
            continue
        magic, seq, nxt, flags, crc = PROG.unpack(chunk[:PROG.size])
        if magic != PROG_MAGIC:
            continue
        if (zlib.crc32(chunk[:PROG_BODY]) & 0xFFFFFFFF) != crc:
            continue
        if best is None or seq > best.seq:
            best = Progress(seq, nxt, flags)
    return best if best is not None else Progress(0, default_next, 0)


def write_progress(path: str, state: Progress, nxt: int, flags: int) -> Progress:
    seq = state.seq + 1
    body = struct.pack("<4sQQB3x", PROG_MAGIC, seq, nxt, flags)
    rec = body + struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        _pwrite_all(fd, rec, (seq & 1) * PROG_SLOT)
        os.fsync(fd)
    finally:
        os.close(fd)
    return Progress(seq, nxt, flags)


# -- journal ----------------------------------------------------------------

class Journal:
    __slots__ = ("gen", "block", "slot", "flags", "wip_crc")

    def __init__(self, gen: int, block: int, slot: int, flags: int,
                 wip_crc: int):
        self.gen = gen
        self.block = block
        self.slot = slot
        self.flags = flags
        self.wip_crc = wip_crc

    @property
    def indexed(self) -> bool:
        return bool(self.flags & JF_INDEXED)


def write_journal(path: str, gen: int, block: int, slot: int, wip_crc: int,
                  flags: int = 0) -> None:
    hdr = struct.pack("<4sQQQI", J_MAGIC, gen, block, slot, flags)
    rec = hdr + struct.pack("<II", zlib.crc32(hdr) & 0xFFFFFFFF, wip_crc)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        _pwrite_all(fd, rec.ljust(JOURNAL_LEN, b"\0"), 0)
        os.fsync(fd)
    finally:
        os.close(fd)
    fsync_dir(os.path.dirname(path))


def read_journal(path: str) -> Journal | None:
    try:
        with open(path, "rb") as fh:
            data = fh.read(JOURNAL_LEN)
    except FileNotFoundError:
        return None
    if len(data) < JRN.size:
        return None
    magic, gen, block, slot, flags, hdr_crc, wip_crc = JRN.unpack(
        data[:JRN.size])
    if magic != J_MAGIC:
        return None
    if (zlib.crc32(data[:JRN_HDR]) & 0xFFFFFFFF) != hdr_crc:
        return None
    return Journal(gen, block, slot, flags, wip_crc)


def write_wip(path: str, old: bytes) -> None:
    if len(old) != BLOCK:
        raise ValueError("wip must be exactly one block")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        _pwrite_all(fd, old, 0)
        os.fsync(fd)
    finally:
        os.close(fd)
    fsync_dir(os.path.dirname(path))


# -- index pre-image --------------------------------------------------------

def write_iwip(path: str, pairs: list[tuple[int, bytes]]) -> None:
    """Persist pre-images of the index blocks an edit is about to mutate.

    ``pairs`` maps index-block *slot* number to the block's old contents.
    """
    if not 1 <= len(pairs) <= IWIP_MAX_PAIRS:
        raise ValueError("iwip holds 1..%d index blocks" % IWIP_MAX_PAIRS)
    if any(len(data) != BLOCK for _, data in pairs):
        raise ValueError("iwip entries must be exactly one block")
    buf = bytearray(IWIP_LEN)
    buf[:IWIP_HDR.size] = IWIP_HDR.pack(IWIP_MAGIC, len(pairs))
    pos = IWIP_HDR.size
    for slot, data in pairs:
        buf[pos:pos + IWIP_PAIR.size] = IWIP_PAIR.pack(slot)
        pos += IWIP_PAIR.size
        buf[pos:pos + BLOCK] = data
        pos += BLOCK
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        _pwrite_all(fd, bytes(buf), 0)
        os.fsync(fd)
    finally:
        os.close(fd)
    fsync_dir(os.path.dirname(path))


def read_iwip(path: str) -> list[tuple[int, bytes]] | None:
    try:
        with open(path, "rb") as fh:
            data = fh.read(IWIP_LEN)
    except FileNotFoundError:
        return None
    if len(data) < IWIP_HDR.size:
        return None
    magic, count = IWIP_HDR.unpack(data[:IWIP_HDR.size])
    if magic != IWIP_MAGIC or not 1 <= count <= IWIP_MAX_PAIRS:
        return None
    out: list[tuple[int, bytes]] = []
    pos = IWIP_HDR.size
    for _ in range(count):
        if pos + IWIP_PAIR.size + BLOCK > len(data):
            return None
        (slot,) = IWIP_PAIR.unpack(data[pos:pos + IWIP_PAIR.size])
        pos += IWIP_PAIR.size
        out.append((slot, bytes(data[pos:pos + BLOCK])))
        pos += BLOCK
    return out


# -- index encoding helpers -------------------------------------------------

def index_blocks_used(data_blocks: int) -> int:
    """Number of volume-head blocks the index of ``data_blocks`` occupies."""
    cnt_bytes = data_blocks * IDX_CONT_OFF_ITEM
    cont_bytes = (data_blocks + 7) // 8
    payload = IDX_CNT_OFF + cnt_bytes + cont_bytes
    return (payload + BLOCK - 1) // BLOCK


def cnt_offset(block: int) -> int:
    """Byte offset of ``cnt[block]`` inside the image."""
    return IDX_CNT_OFF + block * IDX_CONT_OFF_ITEM


def cont_region_offset(data_blocks: int) -> int:
    """Byte offset (inside the image) where the ``cont`` bit mask starts."""
    return IDX_CNT_OFF + data_blocks * IDX_CONT_OFF_ITEM

def cont_bit(data_blocks: int, block: int) -> tuple[int, int]:
    """Byte offset and bit mask of the ``cont`` bit for ``block``."""
    off = cont_region_offset(data_blocks) + block // 8
    return off, 1 << (block & 7)


def pack_header(data_blocks: int, tail_blocks: int, total: int) -> bytes:
    body = struct.pack("<4sIIQQ", IDX_MAGIC, IDX_VERSION, data_blocks,
                       tail_blocks, total)
    hdr = body + struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)
    return hdr.ljust(BLOCK, b"\0")


def unpack_header(block0: bytes) -> dict | None:
    if len(block0) < IDX_HDR.size or block0[:4] != IDX_MAGIC:
        return None
    magic, version, m, n, total, crc = IDX_HDR.unpack(block0[:IDX_HDR.size])
    body = block0[:IDX_HDR_BODY]
    if (zlib.crc32(body) & 0xFFFFFFFF) != crc:
        return None
    if version != IDX_VERSION:
        return None
    return {"version": version, "data_blocks": m, "tail_blocks": n,
            "total": total}


# -- helpers ----------------------------------------------------------------

def crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def _pwrite_all(fd: int, data: bytes, off: int) -> None:
    view = memoryview(data)
    pos = 0
    while pos < len(view):
        n = os.pwrite(fd, view[pos:], off + pos)
        if n <= 0:
            raise OSError("pwrite returned 0")
        pos += n


def fsync_dir(path: str) -> None:
    try:
        fd = os.open(path, os.O_DIRECTORY)
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def unlink_durable(path: str) -> bool:
    try:
        os.unlink(path)
    except FileNotFoundError:
        return False
    fsync_dir(os.path.dirname(path))
    return True
