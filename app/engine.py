"""Core migration engine for the moving-head trial-bench recorder.

A RAW image has ``B`` blocks of 4 KiB; the last ``N`` blocks were free when
the device was pulled::

    [ 0 ............ M-1 ][ M .... B-1 ]        M = B - N
       recorder data          free tail

The upgrade reserves the first ``N`` slots for an index, so the data area must
move *backwards* by N in place: original block ``b`` ends up in slot ``b+N``.
Writing never stops, so everything happens online and in place.

Migration rule (descending copy)
--------------------------------
``k`` counts confirmed-moved blocks.  The moved blocks are always the top
``k`` of the data area, original ``[M-k, M-1]``, now living at slots
``[M-k+N, B-1]``.  One step copies the next batch of ``w = min(N, M-k)``::

    source  [M-k-w, M-k-1]   ->   destination  [M-k-w+N, M-k-1+N]

Because ``w <= N`` the lowest destination is ``>= M-k``, i.e. strictly above
every unmoved source (unmoved originals are ``[0, M-k-1]``), and every
destination is strictly above every source of the batch.  A destination slot
therefore holds either the never-written free tail or an already-copied
(stale) original, so a step is safe to interrupt at any byte and safe to
replay.  After fsyncing the batch the new ``k`` is committed to
``aux/progress``; a crash before that replays the batch, a crash after it
never re-reads data that a later step has overwritten.

When ``k == M`` every original block ``b`` lives at slot ``b+N``; the first N
slots are then zeroed and the download is ``zeros(N) || slots[N..B-1]``.

Online addressing
-----------------
Original block ``b`` is live at slot ``b+N`` iff ``b >= M-k`` (already moved),
otherwise at slot ``b``.  :meth:`_live_slot` switches exactly at the committed
frontier, so a rewrite during migration lands where future steps will either
leave it untouched (moved) or copy it forward (unmoved).

Rewrites are journaled
----------------------
1. stage the slot pre-image in ``aux/wip`` and fsync;
2. write ``aux/journal`` (slot, generation, pre-image CRC) and fsync;
3. write the new block and fsync;
4. unlink the journal and fsync the directory  <- commit point.

If the service is killed between 2 and 4, restart recovery restores the
pre-image, so an interrupted rewrite is always fully undone or fully applied.
A confirmed rewrite (journal gone) is never lost.

Auxiliary space (outside the image, peak total length): progress 64 B +
journal 64 B + wip 4 KiB ~= 4.4 KiB, far below the 64 KiB budget.
"""

from __future__ import annotations

import json
import os
import threading

from . import records

BLOCK = 4096
AUX_LIMIT = 64 * 1024
MAX_BLOCKS = 1 << 20                    # 4 GiB cap; plan.json stays tiny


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
        os.makedirs(self.root, exist_ok=True)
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

    def import_path(self, image_id: str) -> str:
        """The upload is streamed straight into the image file.

        ``plan.json`` is only written once the body is complete, so an aborted
        import never becomes a visible image and no temporary copy of the
        image is needed (which would violate the 64 KiB aux budget).
        """
        _check_id(image_id)
        return self.image_path(image_id)

    def begin_import(self, image_id: str) -> str:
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
        """Undo a torn rewrite.  Idempotent; safe before any operation."""
        journal = records.read_journal(self.journal_path(image_id))
        if journal is None:
            records.unlink_durable(self.wip_path(image_id))
            return None
        old = None
        try:
            old = _read_exact(self.wip_path(image_id), BLOCK)
        except FileNotFoundError:
            old = None
        if old is not None:
            _write_block(self.image_path(image_id), journal.slot, old, fsync=True)
        records.unlink_durable(self.journal_path(image_id))
        records.unlink_durable(self.wip_path(image_id))
        return "rolled_back"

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
    def status(self, image_id: str) -> dict:
        plan = self.plan(image_id)
        prog = records.read_progress(self.progress_path(image_id))
        journal = records.read_journal(self.journal_path(image_id))
        k = min(prog.next, plan.data_blocks)
        complete = k >= plan.data_blocks and prog.zeroed
        worker = self._workers.get(image_id)
        return {
            "id": image_id,
            "blocks": plan.blocks,
            "tail_blocks": plan.N,
            "data_blocks": plan.data_blocks,
            "block_size": BLOCK,
            "moved_blocks": k,
            "remaining_blocks": plan.data_blocks - k,
            "progress": k / plan.data_blocks,
            "complete": complete,
            "paused": prog.paused,
            "zeroed": prog.zeroed,
            "migrating": bool(worker and worker.is_alive()),
            "pending_edit": None if journal is None else {
                "block": journal.block, "slot": journal.slot, "gen": journal.gen},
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
        fd = os.open(self.image_path(image_id), os.O_RDWR)
        try:
            zeros = b"\0" * BLOCK
            for b in range(plan.N):
                records._pwrite_all(fd, zeros, b * BLOCK)
            os.fsync(fd)
        finally:
            os.close(fd)
        records.write_progress(self.progress_path(image_id), prog, prog.next,
                               prog.flags | records.FLAG_ZEROED)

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
                    persist: bool = True, hard_stop: bool = False) -> dict:
        if len(data) != BLOCK:
            raise EngineError("block must be exactly 4096 bytes",
                              code="bad_block", status=422)
        with self.lock(image_id):
            plan = self.plan(image_id)
            if not 0 <= b < plan.data_blocks:
                raise EngineError("block out of range", code="out_of_range", status=404)
            self.recover(image_id)
            prog, k = self._frontier(image_id, plan)
            slot = self._live_slot(plan, k, b)
            self._atomic_edit(image_id, b, slot, data, prog,
                              fault_after_bytes=fault_after_bytes,
                              hard_stop=hard_stop)
            return self.status(image_id)

    def _atomic_edit(self, image_id: str, b: int, slot: int, data: bytes,
                     prog: records.Progress,
                     fault_after_bytes: int | None = None,
                     hard_stop: bool = False) -> None:
        path = self.image_path(image_id)
        old = _read_block(path, slot)
        records.write_wip(self.wip_path(image_id), old)
        records.write_journal(self.journal_path(image_id), prog.seq + 1, b, slot,
                              records.crc32(old))
        if fault_after_bytes is not None:
            fd = os.open(path, os.O_RDWR)
            try:
                n = max(0, min(fault_after_bytes, BLOCK))
                records._pwrite_all(fd, data[:n], slot * BLOCK)
                # simulated crash point: journal and wip remain durable
            finally:
                os.close(fd)
            if hard_stop:
                os._exit(75)
            raise ForcedStop(f"wrote {n} bytes of block {b} into slot {slot}")
        fd = os.open(path, os.O_RDWR)
        try:
            records._pwrite_all(fd, data, slot * BLOCK)
            os.fsync(fd)
        except BaseException:
            _write_block(path, slot, old, fsync=True)
            records.unlink_durable(self.journal_path(image_id))
            records.unlink_durable(self.wip_path(image_id))
            raise
        finally:
            os.close(fd)
        # commit point: durable removal of journal (and dir fsync)
        records.unlink_durable(self.journal_path(image_id))
        records.unlink_durable(self.wip_path(image_id))

    # -- download ----------------------------------------------------------
    def stream(self, image_id: str):
        """Yield ``zeros(N) || slots[N..B-1]``: the migrated image."""
        with self.lock(image_id):
            plan = self.plan(image_id)
            self.recover(image_id)
            prog, k = self._frontier(image_id, plan)
            if k < plan.data_blocks:
                raise EngineError("migration is not complete",
                                  code="not_ready", status=409)
            if not prog.zeroed:
                self._zero_front(image_id, plan, prog)
            fd = os.open(self.image_path(image_id), os.O_RDONLY)
            try:
                zeros = b"\0" * BLOCK
                for _ in range(plan.N):
                    yield zeros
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
