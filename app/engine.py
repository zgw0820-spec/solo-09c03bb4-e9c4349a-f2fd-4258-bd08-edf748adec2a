"""Core engine: in-place migration, trigger index and crash-safe rewrites.

A RAW image has ``B`` blocks of 4 KiB; the last ``N`` blocks were free when
the device was pulled::

    [ 0 ............ M-1 ][ M .... B-1 ]        M = B - N
       recorder data          free tail

The upgrade reserves the first ``N`` slots for an index, so the data area
moves *backwards* by N in place: original block ``b`` ends up in slot
``b+N``.  Writing never stops, so everything happens online and in place.

Migration rule (descending copy)
--------------------------------
``k`` counts confirmed-moved blocks.  The moved blocks are always the top
``k`` of the data area, original ``[M-k, M-1]``, now living at slots
``[M-k+N, B-1]``.  One step copies the next batch of ``w = min(N, M-k)``::

    source  [M-k-w, M-k-1]   ->   destination  [M-k-w+N, M-k-1+N]

Because ``w <= N`` the lowest destination is ``>= M-k``, strictly above
every unmoved source, and every destination is strictly above every source
of the batch.  A destination slot therefore holds either the never-written
free tail or an already-copied (stale) original, so a step is safe to
interrupt at any byte and safe to replay.  After fsyncing the batch the new
``k`` is committed to ``aux/progress``; a crash before that replays the
batch, a crash after it never re-reads data that a later step overwrote.

When ``k == M`` every original block ``b`` lives at slot ``b+N``; the first
N slots are then zeroed and (until an index is built) the download is
``zeros(N) || slots[N..B-1]``.

Online addressing
-----------------
Original block ``b`` is live at slot ``b+N`` iff ``b >= M-k`` (already
moved), otherwise at slot ``b``.  :meth:`_live_slot` switches exactly at the
committed frontier, so a rewrite during migration lands where future steps
will either leave it untouched (moved) or copy it forward (unmoved).

Trigger model
-------------
Each 4 KiB block holds ``BLOCK / 2`` little-endian 16-bit samples; the high
bit is the trigger flag.  Reading original blocks in order, every run of
consecutive flag-1 samples counts as one trigger, and a run is *not* split
across block boundaries.  Per data block ``b`` the index stores ``cnt[b]``
(triggers starting inside the block) and a ``cont`` bit (the block's first
sample belongs to a run continued from block b-1).

Volume-head index
-----------------
Index block 0 is a CRC header (magic, geometry, total trigger count),
followed by the uint32 ``cnt[]`` array and the packed ``cont`` mask.  The
whole index occupies at most ``ceil((1 + 4M + M/8) / BLOCK_PAYLOAD)``
blocks; the upload contract ``M <= 512 N`` guarantees it fits inside the N
reserved slots.  Locating trigger ``t`` scans the prefix sums of ``cnt``
(index blocks only) and reads exactly the one data block holding its first
sample; if ``t`` is out of range no data block is read at all.

Rewrites are journaled (data + index together)
----------------------------------------------
1. stage the data-slot pre-image in ``aux/wip`` and fsync;
2. when an index exists, stage every index block the edit touches in
   ``aux/iwip`` (at most three 4 KiB blocks) and fsync;
3. write ``aux/journal`` (slot, generation, flags, pre-image CRC) and fsync;
4. write the new data block and the rewritten index blocks, fsync;
5. unlink the journal and fsync the directory  <- commit point.

If the service is killed between 3 and 5, restart recovery restores the
pre-image(s) from wip/[iwip], so an interrupted rewrite *and its index
update* are always fully undone together or fully applied together.  A
confirmed rewrite (journal gone) is never lost and triggers are
renumbered according to the new contents.

Auxiliary space (outside the image, peak total length): progress 64 B +
journal 64 B + wip 4 KiB + iwip ~= 16 KiB, below the 64 KiB budget.
"""

from __future__ import annotations

import json
import os
import struct
import threading

from . import records

BLOCK = 4096
SAMPLE = 2
SAMPLES_PER_BLOCK = BLOCK // SAMPLE            # 2048 little-endian words
AUX_LIMIT = 64 * 1024
MAX_BLOCKS = 1 << 20                    # 4 GiB cap; plan.json stays tiny
INDEX_CAPACITY_FACTOR = 512             # M <= 512 * N per upload contract


class ForcedStop(Exception):
    """Raised after a simulated half-block write; the caller must exit hard."""


class EngineError(Exception):
    def __init__(self, message: str, code: str = "bad_request", status: int = 400):
        super().__init__(message)
        self.message = message
        self.code = code
        self.status = status


class Plan:
    def __init__(self, blocks: int, tail_blocks: int):
        self.blocks = blocks
        self.N = tail_blocks
        self.data_blocks = blocks - tail_blocks

    def to_json(self) -> dict:
        return {"blocks": self.blocks, "tail_blocks": self.N,
                "data_blocks": self.data_blocks, "block_size": BLOCK}

    @classmethod
    def from_json(cls, d: dict) -> "Plan":
        p = cls(int(d["blocks"]), int(d["tail_blocks"]))
        if p.blocks < 3 or not 0 < p.N < p.blocks or p.data_blocks < 1:
            raise EngineError("corrupt plan", code="corrupt", status=500)
        return p


class Migrator:
    """All per-image operations; one process-wide lock per image id."""

    def __init__(self, root: str):
        self.root = os.path.abspath(root)
        os.makedirs(root, exist_ok=True)
        self._guard = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}
        self._workers: dict[str, threading.Thread] = {}
        self._stopping = threading.Event()

    # -- paths -----------------------------------------------------------
    def image_dir(self, image_id: str) -> str:
        _check_id(image_id)
        return os.path.join(self.root, image_id)

    def aux_dir(self, image_id: str) -> str:
        return os.path.join(self.image_dir(image_id), "aux")

    def image_path(self, image_id: str) -> str:
        return os.path.join(self.image_dir(image_id), "disk.img")

    def plan_path(self, image_id: str) -> str:
        return os.path.join(self.image_dir(image_id), "plan.json")

    def progress_path(self, image_id: str) -> str:
        return os.path.join(self.aux_dir(image_id), "progress")

    def journal_path(self, image_id: str) -> str:
        return os.path.join(self.aux_dir(image_id), "journal")

    def wip_path(self, image_id: str) -> str:
        return os.path.join(self.aux_dir(image_id), "wip")

    def iwip_path(self, image_id: str) -> str:
        return os.path.join(self.aux_dir(image_id), "iwip")

    def lock(self, image_id: str) -> threading.Lock:
        with self._guard:
            lk = self._locks.get(image_id)
            if lk is None:
                lk = self._locks[image_id] = threading.Lock()
            return lk

    # -- lifecycle --------------------------------------------------------
    def exists(self, image_id: str) -> bool:
        return os.path.exists(self.plan_path(image_id))

    def image_ids(self) -> list[str]:
        out = []
        for name in sorted(os.listdir(self.root)):
            if os.path.isdir(os.path.join(self.root, name)) and self.exists(name):
                out.append(name)
        return out

    def begin_import(self, image_id: str) -> str:
        """The upload is streamed straight into the image file.

        ``plan.json`` is only written once the body is complete, so an aborted
        import never becomes a visible image and no temporary copy of the
        image is needed (which would violate the 64 KiB aux budget).
        """
        _check_id(image_id)
        if self.exists(image_id):
            raise EngineError("image already exists", code="exists", status=409)
        os.makedirs(self.aux_dir(image_id), exist_ok=True)
        path = self.image_path(image_id)
        # discard any leftover from an earlier aborted import
        with open(path, "wb"):
            pass
        return path

    def abort_import(self, image_id: str) -> None:
        try:
            os.unlink(self.image_path(image_id))
        except FileNotFoundError:
            pass
        try:
            for name in os.listdir(self.aux_dir(image_id)):
                os.unlink(os.path.join(self.aux_dir(image_id), name))
        except OSError:
            pass
        try:
            os.rmdir(self.aux_dir(image_id))
            os.rmdir(self.image_dir(image_id))
        except OSError:
            pass

    def finish_import(self, image_id: str, blocks: int, tail_blocks: int,
                      size: int) -> dict:
        _check_id(image_id)
        if not 1 <= blocks <= MAX_BLOCKS:
            raise EngineError(f"block count must be in [1, {MAX_BLOCKS}]",
                              code="bad_geometry", status=422)
        if size != blocks * BLOCK:
            raise EngineError("upload length must equal blocks * 4096",
                              code="bad_geometry", status=422)
        if not 0 < tail_blocks < blocks:
            raise EngineError("tail free blocks must be in (0, blocks)",
                              code="bad_geometry", status=422)
        if blocks - tail_blocks > INDEX_CAPACITY_FACTOR * tail_blocks:
            raise EngineError(
                "data blocks exceed 512x the reserved head blocks; the trigger "
                "index cannot fit in the volume head",
                code="index_overflow", status=422)
        if self.exists(image_id):
            raise EngineError("image already exists", code="exists", status=409)
        fd = os.open(self.image_path(image_id), os.O_RDWR)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        records.write_progress(self.progress_path(image_id),
                               records.Progress(0, 0, 0), 0, 0)
        # plan.json is written last; it is the image's existence marker
        self._write_plan(image_id, Plan(blocks, tail_blocks))
        return self.status(image_id)

    def _write_plan(self, image_id: str, plan: Plan) -> None:
        path = self.plan_path(image_id)
        tmp = path + ".tmp"
        data = json.dumps(plan.to_json(), sort_keys=True).encode()
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            records._pwrite_all(fd, data, 0)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, path)
        records.fsync_dir(os.path.dirname(path))

    def plan(self, image_id: str) -> Plan:
        try:
            with open(self.plan_path(image_id), "rb") as fh:
                return Plan.from_json(json.loads(fh.read()))
        except FileNotFoundError:
            raise EngineError("unknown image", code="not_found", status=404)

    def delete(self, image_id: str) -> None:
        import shutil
        self.wait_idle(image_id)
        with self.lock(image_id):
            path = self.image_dir(image_id)
            if not os.path.isdir(path):
                raise EngineError("unknown image", code="not_found", status=404)
            shutil.rmtree(path)

    # -- recovery ----------------------------------------------------------
    def recover_all(self) -> None:
        for image_id in self.image_ids():
            try:
                with self.lock(image_id):
                    self.recover(image_id)
            except Exception:
                pass

    def recover(self, image_id: str) -> str | None:
        """Roll back a torn rewrite and/or a torn index build.

        Idempotent; safe before any operation.  A torn rewrite touches at most
        one data block, so recovery reads no other part of the data area.
        """
        journal = records.read_journal(self.journal_path(image_id))
        if journal is not None:
            path = self.image_path(image_id)
            try:
                old = _read_exact(self.wip_path(image_id), BLOCK)
            except FileNotFoundError:
                old = None
            if old is not None:
                _write_block(path, journal.slot, old, fsync=True)
            if journal.indexed:
                # restore every index block the open edit had staged
                pairs = records.read_iwip(self.iwip_path(image_id))
                if pairs:
                    for idx_slot, idx_old in pairs:
                        _write_block(path, idx_slot, idx_old, fsync=True)
            records.unlink_durable(self.journal_path(image_id))
            records.unlink_durable(self.wip_path(image_id))
            records.unlink_durable(self.iwip_path(image_id))
            result = "rolled_back"
        else:
            records.unlink_durable(self.wip_path(image_id))
            records.unlink_durable(self.iwip_path(image_id))
            result = None

        prog = records.read_progress(self.progress_path(image_id))
        if prog.index_building:
            # the header was never committed: discard the partial index and
            # give the whole reserved head back as zeros
            plan = self.plan(image_id)
            self._zero_head(image_id, plan)
            records.write_progress(self.progress_path(image_id), prog, prog.next,
                                   prog.flags
                                   & ~records.FLAG_INDEX_BUILDING)
            result = result or "index_rolled_back"
        return result

    def auto_resume(self) -> None:
        """Restart migration for images that were mid-run when the service died."""
        for image_id in self.image_ids():
            try:
                with self.lock(image_id):
                    plan = self.plan(image_id)
                    prog = records.read_progress(self.progress_path(image_id))
                    self.recover(image_id)
                    prog = records.read_progress(self.progress_path(image_id))
                    if prog.next >= plan.data_blocks and not prog.zeroed:
                        # crashed between committing the last batch and zeroing
                        self._zero_front(image_id, plan, prog)
                        continue
                    should = (prog.started and not prog.paused
                              and prog.next < plan.data_blocks)
                if should:
                    self.start_migration(image_id)
            except Exception:
                continue

    def shutdown(self) -> None:
        self._stopping.set()
        for image_id in list(self._workers):
            self.wait_idle(image_id, timeout=10)

    # -- status ------------------------------------------------------------
    def _read_index_header(self, image_id: str) -> dict | None:
        fd = os.open(self.image_path(image_id), os.O_RDONLY)
        try:
            block0 = os.pread(fd, BLOCK, 0)
        finally:
            os.close(fd)
        if len(block0) != BLOCK:
            return None
        return records.unpack_header(block0)

    def status(self, image_id: str) -> dict:
        plan = self.plan(image_id)
        # A torn index build or an open journal left by a killed process must
        # be settled before reporting, so a plain GET right after restart sees
        # the recovered (rolled-back) state rather than a stale header.
        prog0 = records.read_progress(self.progress_path(image_id))
        if prog0.index_building or os.path.exists(
                self.journal_path(image_id)):
            self.recover(image_id)
        prog = records.read_progress(self.progress_path(image_id))
        journal = records.read_journal(self.journal_path(image_id))
        k = min(prog.next, plan.data_blocks)
        hdr = self._read_index_header(image_id)
        # a partially written header surviving a crash must never count as an
        # index: only a CRC-valid header with no open build flag is committed
        indexed = hdr is not None and not prog.index_building
        complete = k >= plan.data_blocks and prog.zeroed
        worker = self._workers.get(image_id)
        return {
            "id": image_id,
            "blocks": plan.blocks,
            "tail_blocks": plan.N,
            "data_blocks": plan.data_blocks,
            "block_size": BLOCK,
            "samples_per_block": SAMPLES_PER_BLOCK,
            "moved_blocks": k,
            "remaining_blocks": plan.data_blocks - k,
            "progress": k / plan.data_blocks,
            "complete": complete,
            "paused": prog.paused,
            "zeroed": prog.zeroed,
            "migrating": bool(worker and worker.is_alive()),
            "indexed": indexed,
            "index_building": prog.index_building,
            "index_blocks": records.index_blocks_used(plan.data_blocks),
            "trigger_total": None if hdr is None else hdr["total"],
            "pending_edit": None if journal is None else {
                "block": journal.block, "slot": journal.slot, "gen": journal.gen,
                "indexed": journal.indexed},
            "aux_bytes": self.aux_bytes(image_id),
            "aux_limit": AUX_LIMIT,
        }

    def aux_bytes(self, image_id: str) -> int:
        """Peak-meaningful total length of auxiliary files for this image."""
        total = 0
        try:
            total += os.path.getsize(self.plan_path(image_id))
        except OSError:
            pass
        try:
            names = os.listdir(self.aux_dir(image_id))
        except FileNotFoundError:
            return total
        for name in names:
            try:
                total += os.path.getsize(os.path.join(self.aux_dir(image_id), name))
            except OSError:
                pass
        return total

    # -- migration ---------------------------------------------------------
    def _frontier(self, image_id: str, plan: Plan) -> tuple[records.Progress, int]:
        prog = records.read_progress(self.progress_path(image_id))
        return prog, min(prog.next, plan.data_blocks)

    def migrate_step(self, image_id: str, budget: int | None = None,
                     fault_after_bytes: int | None = None,
                     persist: bool = True, hard_stop: bool = False) -> dict:
        with self.lock(image_id):
            plan = self.plan(image_id)
            self.recover(image_id)
            prog, k = self._frontier(image_id, plan)
            if prog.paused:
                raise EngineError("migration is paused", code="paused", status=409)
            if k >= plan.data_blocks:
                self._zero_front(image_id, plan, prog)
                return self.status(image_id)
            width = min(plan.N, plan.data_blocks - k)
            if budget is not None and budget > 0:
                width = min(width, max(1, budget // BLOCK))
            first_src = plan.data_blocks - k - width
            path = self.image_path(image_id)
            fd = os.open(path, os.O_RDWR)
            try:
                for i in range(width - 1, -1, -1):
                    src = (first_src + i) * BLOCK
                    dst = (first_src + i + plan.N) * BLOCK
                    data = os.pread(fd, BLOCK, src)
                    if len(data) != BLOCK:
                        raise EngineError("short read", code="corrupt", status=500)
                    if fault_after_bytes is not None:
                        n = max(0, min(fault_after_bytes, BLOCK))
                        records._pwrite_all(fd, data[:n], dst)
                        detail = (f"wrote {n} bytes of block {first_src + i} "
                                  f"into slot {first_src + i + plan.N}")
                        if hard_stop:
                            os._exit(75)
                        raise ForcedStop(detail)
                    records._pwrite_all(fd, data, dst)
                os.fsync(fd)
            finally:
                os.close(fd)
            if persist:
                records.write_progress(self.progress_path(image_id), prog,
                                       k + width, prog.flags)
                if k + width >= plan.data_blocks:
                    prog2 = records.read_progress(self.progress_path(image_id))
                    self._zero_front(image_id, plan, prog2)
            return self.status(image_id)

    def _zero_front(self, image_id: str, plan: Plan, prog: records.Progress) -> None:
        if prog.next < plan.data_blocks or prog.zeroed:
            return
        self._zero_head(image_id, plan)
        records.write_progress(self.progress_path(image_id), prog, prog.next,
                               prog.flags | records.FLAG_ZEROED)

    def _zero_head(self, image_id: str, plan: Plan) -> None:
        """Write zeros into all N reserved head slots and fsync."""
        fd = os.open(self.image_path(image_id), os.O_RDWR)
        try:
            zeros = b"\0" * BLOCK
            for b in range(plan.N):
                records._pwrite_all(fd, zeros, b * BLOCK)
            os.fsync(fd)
        finally:
            os.close(fd)

    def start_migration(self, image_id: str, chunk: int = 64) -> dict:
        with self.lock(image_id):
            plan = self.plan(image_id)
            prog = records.read_progress(self.progress_path(image_id))
            if prog.paused:
                raise EngineError("migration is paused", code="paused", status=409)
            if not prog.started:
                prog = records.write_progress(self.progress_path(image_id), prog,
                                              prog.next,
                                              prog.flags | records.FLAG_STARTED)
            if prog.next >= plan.data_blocks:
                self._zero_front(image_id, plan, prog)
                return self.status(image_id)
            worker = self._workers.get(image_id)
            if worker is not None and worker.is_alive():
                return self.status(image_id)
            t = threading.Thread(target=self._run_worker, args=(image_id, chunk),
                                 name=f"migrate-{image_id}", daemon=True)
            self._workers[image_id] = t
            t.start()
            return self.status(image_id)

    def _run_worker(self, image_id: str, chunk: int) -> None:
        try:
            while not self._stopping.is_set():
                with self.lock(image_id):
                    plan = self.plan(image_id)
                    prog = records.read_progress(self.progress_path(image_id))
                    if prog.paused or prog.next >= plan.data_blocks:
                        if prog.next >= plan.data_blocks:
                            self._zero_front(image_id, plan, prog)
                        return
                try:
                    self.migrate_step(image_id, budget=max(1, chunk) * BLOCK)
                except ForcedStop:
                    return
                except EngineError:
                    return
        finally:
            with self._guard:
                if self._workers.get(image_id) is threading.current_thread():
                    self._workers.pop(image_id, None)

    def wait_idle(self, image_id: str, timeout: float = 30.0) -> None:
        worker = self._workers.get(image_id)
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout)

    def pause(self, image_id: str) -> dict:
        with self.lock(image_id):
            self.plan(image_id)
            prog = records.read_progress(self.progress_path(image_id))
            records.write_progress(self.progress_path(image_id), prog, prog.next,
                                   prog.flags | records.FLAG_PAUSED)
            return self.status(image_id)

    def resume(self, image_id: str) -> dict:
        with self.lock(image_id):
            self.plan(image_id)
            prog = records.read_progress(self.progress_path(image_id))
            prog = records.write_progress(self.progress_path(image_id), prog,
                                          prog.next,
                                          prog.flags & ~records.FLAG_PAUSED)
        self.start_migration(image_id)
        return self.status(image_id)

    # -- addressing --------------------------------------------------------
    def _live_slot(self, plan: Plan, k: int, b: int) -> int:
        if b >= plan.data_blocks - k:      # moved: original b -> slot b+N
            return b + plan.N
        return b                            # not moved yet

    def read_block(self, image_id: str, b: int) -> bytes:
        with self.lock(image_id):
            plan = self.plan(image_id)
            if not 0 <= b < plan.data_blocks:
                raise EngineError("block out of range", code="out_of_range", status=404)
            self.recover(image_id)
            _, k = self._frontier(image_id, plan)
            return _read_block(self.image_path(image_id), self._live_slot(plan, k, b))

    def write_block(self, image_id: str, b: int, data: bytes,
                    fault_after_bytes: int | None = None,
                    fault_target: str = "data",
                    persist: bool = True, hard_stop: bool = False) -> dict:
        if len(data) != BLOCK:
            raise EngineError("block must be exactly 4096 bytes",
                              code="bad_block", status=422)
        if fault_target not in ("data", "index"):
            raise EngineError("fault_target must be data or index",
                              code="bad_request", status=400)
        with self.lock(image_id):
            plan = self.plan(image_id)
            if not 0 <= b < plan.data_blocks:
                raise EngineError("block out of range", code="out_of_range", status=404)
            self.recover(image_id)
            prog, k = self._frontier(image_id, plan)
            slot = self._live_slot(plan, k, b)
            hdr = self._read_index_header(image_id)
            self._atomic_edit(image_id, plan, b, slot, data, prog,
                              indexed=hdr is not None,
                              fault_after_bytes=fault_after_bytes,
                              fault_target=fault_target,
                              hard_stop=hard_stop)
            return self.status(image_id)

    def _atomic_edit(self, image_id: str, plan: Plan, b: int, slot: int,
                     data: bytes, prog: records.Progress, indexed: bool,
                     fault_after_bytes: int | None = None,
                     fault_target: str = "data",
                     hard_stop: bool = False) -> None:
        path = self.image_path(image_id)
        old = _read_block(path, slot)
        # 1. durable data pre-image
        records.write_wip(self.wip_path(image_id), old)

        idx_pairs: list[tuple[int, bytes]] = []
        new_idx: dict[int, bytes] = {}
        if indexed:
            # Compute the index delta of the new contents and snapshot every
            # index block the update touches.  Rewriting block b changes:
            #   * cnt[b] and cont[b]            (its own starts / continuation)
            #   * cnt[b+1] and cont[b+1]        (the successor's first sample
            #     starts a fresh run iff its own flag and b's new last flag)
            #   * the header total
            # All of them commit or roll back together.
            fd = os.open(path, os.O_RDWR)
            try:
                m = plan.data_blocks
                _, k = self._frontier(image_id, plan)
                prev_flag = self._prev_flag_locked(image_id, plan, fd, b)
                old_cnt, _old_cont = self._block_index_locked(plan, fd, b)
                new_cnt, new_cont, _ = self._scan_block(data, prev_flag)
                new_last_flag = bool(data[BLOCK - 1] & 0x80)
                hdr = records.unpack_header(os.pread(fd, BLOCK, 0))
                if hdr is None:
                    raise EngineError("index header missing",
                                      code="corrupt", status=500)

                # successor block (if any): recompute its cnt from its own
                # current contents using the rewritten predecessor's last flag
                old_next_cnt = 0
                new_next_cnt = 0
                if b + 1 < m:
                    nxt_slot = self._live_slot(plan, k, b + 1)
                    nxt_data = os.pread(fd, BLOCK, nxt_slot * BLOCK)
                    if len(nxt_data) != BLOCK:
                        raise EngineError("short read of successor block",
                                          code="corrupt", status=500)
                    old_next_cnt, _ = self._block_index_locked(plan, fd, b + 1)
                    new_next_cnt, _, _ = self._scan_block(nxt_data,
                                                          new_last_flag)

                touched = {0}
                cnt_slot = records.cnt_offset(b) // BLOCK
                cont_off, _ = records.cont_bit(m, b)
                cont_slot = cont_off // BLOCK
                touched.update((cnt_slot, cont_slot))
                if b + 1 < m:
                    nxt_cnt_slot = records.cnt_offset(b + 1) // BLOCK
                    nxt_off, _ = records.cont_bit(m, b + 1)
                    nxt_cont_slot = nxt_off // BLOCK
                    touched.update((nxt_cnt_slot, nxt_cont_slot))
                for idx_slot in sorted(touched):
                    idx_old = os.pread(fd, BLOCK, idx_slot * BLOCK)
                    if len(idx_old) != BLOCK:
                        raise EngineError("short index read",
                                          code="corrupt", status=500)
                    idx_pairs.append((idx_slot, idx_old))
                # 2. durable index pre-images (before any image mutation)
                records.write_iwip(self.iwip_path(image_id), idx_pairs)

                idx_new = {s: bytearray(d) for s, d in idx_pairs}
                # cnt[b]
                co = records.cnt_offset(b)
                struct.pack_into("<I", idx_new[cnt_slot],
                                 co - cnt_slot * BLOCK, new_cnt)
                # cont bit b
                _, mask = records.cont_bit(m, b)
                cell = idx_new[cont_slot]
                bit_off = cont_off - cont_slot * BLOCK
                if new_cont:
                    cell[bit_off] |= mask
                else:
                    cell[bit_off] &= ~mask
                if b + 1 < m:
                    # cnt[b+1]
                    nco = records.cnt_offset(b + 1)
                    struct.pack_into("<I", idx_new[nxt_cnt_slot],
                                     nco - nxt_cnt_slot * BLOCK, new_next_cnt)
                    # cont bit b+1
                    nxt_off, nxt_mask = records.cont_bit(m, b + 1)
                    nxt_cell = idx_new[nxt_cont_slot]
                    nxt_bit_off = nxt_off - nxt_cont_slot * BLOCK
                    nxt_first_flag = bool(nxt_data[1] & 0x80)
                    if nxt_first_flag and new_last_flag:
                        nxt_cell[nxt_bit_off] |= nxt_mask
                    else:
                        nxt_cell[nxt_bit_off] &= ~nxt_mask
                # header total: only cnt[b] and cnt[b+1] change the count.
                # Update the 32-byte header in place; block 0 also holds the
                # first cnt/cont entries, so it must never be overwritten whole.
                idx_new[0][:records.IDX_HDR.size] = records.pack_header(
                    m, plan.N,
                    (hdr["total"] + (new_cnt - old_cnt)
                     + (new_next_cnt - old_next_cnt)) & 0xFFFFFFFF
                )[:records.IDX_HDR.size]
                new_idx = {s: bytes(v) for s, v in idx_new.items()}
            finally:
                os.close(fd)

        # 3. durable journal -> commit point is its durable removal in step 5
        records.write_journal(self.journal_path(image_id), prog.seq + 1, b, slot,
                              records.crc32(old),
                              flags=records.JF_INDEXED if indexed else 0)

        fd = os.open(path, os.O_RDWR)
        torn = False
        try:
            n_fault = (max(0, min(fault_after_bytes, BLOCK))
                       if fault_after_bytes is not None else None)
            if n_fault is not None and indexed and fault_target == "index":
                # tear the first touched index block before touching data
                first_slot = idx_pairs[0][0]
                records._pwrite_all(fd, new_idx[first_slot][:n_fault],
                                    first_slot * BLOCK)
                torn = True
            else:
                payload = data if n_fault is None else data[:n_fault]
                records._pwrite_all(fd, payload, slot * BLOCK)
                if n_fault is not None and fault_target == "data":
                    torn = True
                if indexed and not torn:
                    for idx_slot, idx_data in new_idx.items():
                        records._pwrite_all(fd, idx_data, idx_slot * BLOCK)
            os.fsync(fd)
        except BaseException:
            os.close(fd)
            self._rollback_open_edit(image_id, path, indexed)
            raise
        else:
            os.close(fd)

        if torn:
            detail = (f"wrote {n_fault} bytes of "
                      + ("an index block" if fault_target == "index"
                         else f"data block {b} (slot {slot})"))
            if hard_stop:
                os._exit(75)
            raise ForcedStop(detail)

        # 5. commit: durable removal of the journal (+ pre-images)
        records.unlink_durable(self.journal_path(image_id))
        records.unlink_durable(self.wip_path(image_id))
        records.unlink_durable(self.iwip_path(image_id))

    def _rollback_open_edit(self, image_id: str, path: str,
                            indexed: bool) -> None:
        journal = records.read_journal(self.journal_path(image_id))
        if journal is None:
            return
        try:
            old = _read_exact(self.wip_path(image_id), BLOCK)
            _write_block(path, journal.slot, old, fsync=True)
        except FileNotFoundError:
            pass
        if indexed:
            pairs = records.read_iwip(self.iwip_path(image_id))
            if pairs:
                for idx_slot, idx_old in pairs:
                    _write_block(path, idx_slot, idx_old, fsync=True)
        records.unlink_durable(self.journal_path(image_id))
        records.unlink_durable(self.wip_path(image_id))
        records.unlink_durable(self.iwip_path(image_id))

    # -- trigger scanning --------------------------------------------------
    @staticmethod
    def _scan_block(data: bytes, prev_flag: bool) -> tuple[int, bool, int]:
        """Return (triggers starting here, first-sample continuation, cnt).

        A trigger starts at sample ``i`` when its flag is 1 and the flag
        immediately before it (the previous block's last sample when ``i`` is
        0) was 0.  Runs spanning a block boundary are therefore counted once,
        at their true first sample.
        """
        flags = bytes(data[i * 2 + 1] & 0x80 for i in range(SAMPLES_PER_BLOCK))
        cont = bool(flags[0] and prev_flag)
        cnt = 0
        for i, bit in enumerate(flags):
            prior = prev_flag if i == 0 else bool(flags[i - 1])
            if bit and not prior:
                cnt += 1
        return cnt, cont, cnt

    def _block_index_locked(self, plan: Plan, fd: int,
                            b: int) -> tuple[int, bool]:
        co = records.cnt_offset(b)
        (cnt,) = struct.unpack("<I", os.pread(fd, 4, co))
        cont_off, mask = records.cont_bit(plan.data_blocks, b)
        bit_byte = os.pread(fd, 1, cont_off)
        cont = bool(bit_byte and bit_byte[0] & mask)
        return cnt, cont

    def _prev_flag_locked(self, image_id: str, plan: Plan, fd: int,
                          b: int) -> bool:
        """High bit of the sample immediately before block ``b``."""
        if b == 0:
            return False
        _, k = self._frontier(image_id, plan)
        prev_slot = self._live_slot(plan, k, b - 1)
        last = os.pread(fd, 2, (prev_slot + 1) * BLOCK - 2)
        if len(last) != 2:
            raise EngineError("short read of previous block",
                              code="corrupt", status=500)
        return bool(last[1] & 0x80)

    # -- index build -------------------------------------------------------
    def build_index(self, image_id: str, fault_after_bytes: int | None = None,
                    hard_stop: bool = False) -> dict:
        """Scan every data block once and publish the volume-head index.

        The CRC header is written last, so any crash (including a half-written
        index block) leaves no committed index: recovery zeroes the head again.
        """
        with self.lock(image_id):
            plan = self.plan(image_id)
            self.recover(image_id)
            prog, k = self._frontier(image_id, plan)
            if k < plan.data_blocks or not prog.zeroed:
                raise EngineError("migration must finish before building the index",
                                  code="not_ready", status=409)
            if self._read_index_header(image_id) is not None:
                raise EngineError("index already built",
                                  code="exists", status=409)
            used = records.index_blocks_used(plan.data_blocks)
            if used > plan.N:
                raise EngineError("index does not fit in the reserved head",
                                  code="index_overflow", status=422)

            # mark an open build so a crash can zero the partial head
            records.write_progress(self.progress_path(image_id), prog, prog.next,
                                   prog.flags | records.FLAG_INDEX_BUILDING)
            m = plan.data_blocks
            cnt = [0] * m
            cont = bytearray((m + 7) // 8)
            total = 0
            prev_flag = False
            fd = os.open(self.image_path(image_id), os.O_RDWR)
            try:
                for b in range(m):
                    slot = b + plan.N
                    data = os.pread(fd, BLOCK, slot * BLOCK)
                    if len(data) != BLOCK:
                        raise EngineError("short read during index build",
                                          code="corrupt", status=500)
                    c, is_cont, _ = self._scan_block(data, prev_flag)
                    cnt[b] = c
                    total += c
                    if is_cont:
                        cont[b // 8] |= 1 << (b & 7)
                    prev_flag = bool(data[BLOCK - 1] & 0x80)

                # assemble index blocks in memory and write them in slot order;
                # slot 0 (header) is committed last.  The 32-byte header and
                # the start of cnt[] share the first index block.
                image = bytearray(used * BLOCK)
                image[0:BLOCK] = records.pack_header(m, plan.N, total)
                for b in range(m):
                    struct.pack_into("<I", image, records.cnt_offset(b), cnt[b])
                cont_base = records.cont_region_offset(m)
                image[cont_base:cont_base + len(cont)] = cont

                # Write slot 0 (the header block) first and tear it on fault:
                # a half-written header fails the CRC check, so recovery always
                # classifies the build as uncommitted and zeroes the head.
                # The remaining index blocks are only published after a durable
                # header exists, which is why the header is re-written last on
                # the success path below.
                if fault_after_bytes is not None:
                    n = max(0, min(fault_after_bytes, BLOCK))
                    records._pwrite_all(fd, bytes(image[:n]), 0)
                    detail = f"wrote {n} bytes of index header block"
                    if hard_stop:
                        os._exit(75)
                    raise ForcedStop(detail)

                for idx_slot in range(1, used):
                    records._pwrite_all(fd,
                                        bytes(image[idx_slot * BLOCK:
                                                    (idx_slot + 1) * BLOCK]),
                                        idx_slot * BLOCK)
                # header re-written (unchanged) last as the commit point, then
                # the whole head is fsynced
                records._pwrite_all(fd, bytes(image[:BLOCK]), 0)
                os.fsync(fd)
            finally:
                os.close(fd)

            prog = records.read_progress(self.progress_path(image_id))
            records.write_progress(self.progress_path(image_id), prog, prog.next,
                                   prog.flags & ~records.FLAG_INDEX_BUILDING)
            return self.status(image_id)

    # -- trigger location --------------------------------------------------
    def locate_trigger(self, image_id: str, t: int) -> dict:
        if t < 1:
            raise EngineError("trigger ordinal must be >= 1",
                              code="bad_ordinal", status=400)
        with self.lock(image_id):
            plan = self.plan(image_id)
            self.recover(image_id)
            hdr = self._read_index_header(image_id)
            if hdr is None:
                raise EngineError("index not built",
                                  code="no_index", status=409)
            if hdr["data_blocks"] != plan.data_blocks:
                raise EngineError("index geometry mismatch",
                                  code="corrupt", status=500)
            m = plan.data_blocks
            total = hdr["total"]
            if t > total:
                # ordinal unknown: answer from the index alone, no data reads
                return {"found": False, "ordinal": t, "trigger_total": total,
                        "block": None, "sample": None}

            fd = os.open(self.image_path(image_id), os.O_RDONLY)
            try:
                # prefix-sum scan over cnt[] (index blocks only) to find the
                # data block where trigger t starts
                prefix = 0
                hit = -1
                rank_in_block = 0
                for b in range(m):
                    (c,) = struct.unpack(
                        "<I", os.pread(fd, 4, records.cnt_offset(b)))
                    if prefix + c >= t and hit < 0:
                        hit = b
                        rank_in_block = t - prefix      # 1-based within block
                        break
                    prefix += c
                if hit < 0:
                    # inconsistent index: treat as not found, still no data read
                    return {"found": False, "ordinal": t, "trigger_total": total,
                            "block": None, "sample": None}

                # exactly one data block is read; the sample position is then
                # derived inside this same locked snapshot.  The cont bit for
                # the hit block lives in the index area (not a second data
                # block) and tells whether its first sample continues a run.
                _, k = self._frontier(image_id, plan)
                slot = self._live_slot(plan, k, hit)
                data = os.pread(fd, BLOCK, slot * BLOCK)
                if len(data) != BLOCK:
                    raise EngineError("short read of hit block",
                                      code="corrupt", status=500)
                cont_off, cont_mask = records.cont_bit(m, hit)
                cont_byte = os.pread(fd, 1, cont_off)
                opening_cont = bool(cont_byte and cont_byte[0] & cont_mask)
            finally:
                os.close(fd)

            # the rank_in_block-th rising edge inside this block; an opening
            # run continued from the previous block (opening_cont) is not a
            # rising edge, so its flagged first sample must not be counted
            sample = -1
            seen = 0
            prev = opening_cont
            for i in range(SAMPLES_PER_BLOCK):
                flag = bool(data[i * 2 + 1] & 0x80)
                if flag and not prev:
                    seen += 1
                    if seen == rank_in_block:
                        sample = i
                        break
                prev = flag
            if sample < 0:
                raise EngineError("index/content mismatch while locating trigger",
                                  code="corrupt", status=500)
            word = struct.unpack_from("<H", data, sample * 2)[0]
            return {
                "found": True,
                "ordinal": t,
                "trigger_total": total,
                "block": hit,
                "slot": slot,
                "sample": sample,
                "word": word,
                "flag": 1,
                "block_hex": data.hex(),
            }

    # -- download ----------------------------------------------------------
    def stream(self, image_id: str):
        """Yield the final, same-length image.

        With an index the reserved head is streamed verbatim (index preserved);
        without one it is zero-filled as after the plain migration.
        """
        with self.lock(image_id):
            plan = self.plan(image_id)
            self.recover(image_id)
            prog, k = self._frontier(image_id, plan)
            if k < plan.data_blocks:
                raise EngineError("migration is not complete",
                                  code="not_ready", status=409)
            if not prog.zeroed:
                self._zero_front(image_id, plan, prog)
            hdr = self._read_index_header(image_id)
            fd = os.open(self.image_path(image_id), os.O_RDONLY)
            try:
                if hdr is None:
                    zeros = b"\0" * BLOCK
                    for _ in range(plan.N):
                        yield zeros
                else:
                    for b in range(plan.N):
                        head = os.pread(fd, BLOCK, b * BLOCK)
                        if len(head) != BLOCK:
                            raise EngineError("short read during export",
                                              code="corrupt", status=500)
                        yield head
                for b in range(plan.data_blocks):
                    data = os.pread(fd, BLOCK, (b + plan.N) * BLOCK)
                    if len(data) != BLOCK:
                        raise EngineError("short read during export",
                                          code="corrupt", status=500)
                    yield data
            finally:
                os.close(fd)

    def export_to_file(self, image_id: str, dest: str) -> dict:
        size = 0
        with open(dest, "wb") as fh:
            for chunk in self.stream(image_id):
                fh.write(chunk)
                size += len(chunk)
        return {"bytes": size}


# -- helpers ----------------------------------------------------------------

def _check_id(image_id: str) -> None:
    ok = (
        bool(image_id)
        and len(image_id) <= 64
        and all(c.isalnum() or c in "-_." for c in image_id)
        and image_id not in (".", "..")
    )
    if not ok:
        raise EngineError("invalid image id", code="bad_id", status=400)


def _read_block(path: str, b: int) -> bytes:
    fd = os.open(path, os.O_RDONLY)
    try:
        data = os.pread(fd, BLOCK, b * BLOCK)
    finally:
        os.close(fd)
    if len(data) != BLOCK:
        raise EngineError("short read", code="corrupt", status=500)
    return data


def _write_block(path: str, b: int, data: bytes, fsync: bool = False) -> None:
    fd = os.open(path, os.O_RDWR)
    try:
        records._pwrite_all(fd, data, b * BLOCK)
        if fsync:
            os.fsync(fd)
    finally:
        os.close(fd)


def _read_exact(path: str, n: int) -> bytes:
    with open(path, "rb") as fh:
        data = fh.read(n)
    if len(data) != n:
        raise FileNotFoundError(path)
    return data
