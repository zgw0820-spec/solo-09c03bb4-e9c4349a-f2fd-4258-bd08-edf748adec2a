"""Tiny durable auxiliary records.

The device grants only 64 KiB outside the image, so every auxiliary file has
a fixed, small size:

    plan.json   ~150 B   geometry (written last, acts as creation marker)
    progress      64 B   two-slot CRC record: frontier + flags
    journal       64 B   one rewrite journal (exists only while an edit is open)
    wip         4 KiB    pre-image of the slot being rewritten

``progress`` alternates between two 32-byte slots.  A commit pwrites the
inactive slot and fsyncs, so a torn write always leaves the previous record
readable.  A rewrite fsyncs its wip and journal *before* touching the image;
removing the journal (plus a directory fsync) is the commit point.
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

# -- journal ----------------------------------------------------------------

J_MAGIC = b"JRN1"
JRN = struct.Struct("<4sQQQII")            # 36 bytes
JRN_HDR = 28                               # bytes covered by CRC (<4sQQQ>)
JOURNAL_LEN = 64

WIP_LEN = BLOCK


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
    __slots__ = ("gen", "block", "slot", "wip_crc")

    def __init__(self, gen: int, block: int, slot: int, wip_crc: int):
        self.gen = gen
        self.block = block
        self.slot = slot
        self.wip_crc = wip_crc


def write_journal(path: str, gen: int, block: int, slot: int, wip_crc: int) -> None:
    hdr = struct.pack("<4sQQQ", J_MAGIC, gen, block, slot)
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
    magic, gen, block, slot, hdr_crc, wip_crc = JRN.unpack(data[:JRN.size])
    if magic != J_MAGIC:
        return None
    if (zlib.crc32(data[:JRN_HDR]) & 0xFFFFFFFF) != hdr_crc:
        return None
    return Journal(gen, block, slot, wip_crc)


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
