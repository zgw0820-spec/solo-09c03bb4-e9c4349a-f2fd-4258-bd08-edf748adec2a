"""HTTP service for the recorder upgrade.

Routes
------
GET    /                                 browser UI
GET    /api/config                       block size, aux limit
GET    /api/images                       list images with status
PUT    /api/images/{id}?tail_blocks=N    import a raw image (body streamed)
GET    /api/images/{id}                  status / progress
POST   /api/images/{id}/migrate/start    start/resume background migration
POST   /api/images/{id}/migrate/step     one batch (budget, fault_bytes, hard_stop)
POST   /api/images/{id}/migrate/pause
POST   /api/images/{id}/migrate/resume
GET    /api/images/{id}/blocks/{b}       read by original block number
PUT    /api/images/{id}/blocks/{b}       atomic rewrite by original block number
                                         (?fault_bytes=&fault_target=data|index&hard_stop=)
POST   /api/images/{id}/index/build      build the volume-head trigger index
GET    /api/images/{id}/triggers/{t}     locate trigger ordinal t (1-based)
GET    /api/images/{id}/download         final image, same length as the disk
DELETE /api/images/{id}                  remove an image

The upload body is written straight into ``disk.img`` as it arrives; no
temporary copy of the image is ever made, so the auxiliary files outside the
image stay tiny (``plan.json`` + ``aux/*``).
"""

from __future__ import annotations

import os

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse

from .engine import AUX_LIMIT, BLOCK, EngineError, ForcedStop, Migrator, _check_id

MAX_UPLOAD = 4 * 1024 * 1024 * 1024


def _default_root() -> str:
    root = os.environ.get("RECORDER_DATA")
    if root:
        return root
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "data")


def create_app(data_root: str | None = None) -> FastAPI:
    from contextlib import asynccontextmanager

    root = data_root or _default_root()
    mig = Migrator(root)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        mig.recover_all()
        mig.auto_resume()
        yield
        mig.shutdown()

    app = FastAPI(title="Vibration recorder upgrade", version="1.0",
                  lifespan=lifespan)
    app.state.migrator = mig

    @app.exception_handler(EngineError)
    async def _engine_error(_request: Request, exc: EngineError):
        return JSONResponse({"error": exc.message, "code": exc.code},
                            status_code=exc.status)

    @app.get("/")
    async def index():
        here = os.path.dirname(os.path.abspath(__file__))
        for web in (os.path.join(here, "..", "web", "index.html"),
                    os.path.join(here, "web", "index.html")):
            if os.path.exists(web):
                return FileResponse(web)
        raise EngineError("UI not found", code="missing_ui", status=500)

    @app.get("/api/config")
    async def config():
        return {"block_size": BLOCK, "aux_limit": AUX_LIMIT,
                "max_upload": MAX_UPLOAD}

    @app.get("/api/images")
    async def images():
        return {"images": [mig.status(i) for i in mig.image_ids()]}

    @app.put("/api/images/{image_id}")
    async def import_image(image_id: str, request: Request,
                           tail_blocks: int, blocks: int | None = None):
        _check_id(image_id)
        path = mig.begin_import(image_id)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        size = 0
        try:
            async for chunk in request.stream():
                if not chunk:
                    continue
                size += len(chunk)
                if size > MAX_UPLOAD:
                    raise EngineError("image too large", code="too_large", status=413)
                _pwrite_all(fd, chunk, size - len(chunk))
            os.fsync(fd)
        except BaseException:
            os.close(fd)
            mig.abort_import(image_id)
            raise
        else:
            os.close(fd)

        if size == 0 or size % BLOCK:
            mig.abort_import(image_id)
            raise EngineError("upload length must be a positive multiple of 4096",
                              code="bad_geometry", status=422)
        counted = size // BLOCK
        if blocks is not None and blocks != counted:
            mig.abort_import(image_id)
            raise EngineError("declared blocks do not match upload length",
                              code="bad_geometry", status=422)
        try:
            return JSONResponse(
                mig.finish_import(image_id, counted, tail_blocks, size),
                status_code=201)
        except BaseException:
            mig.abort_import(image_id)
            raise

    @app.get("/api/images/{image_id}")
    async def status(image_id: str):
        return mig.status(image_id)

    @app.post("/api/images/{image_id}/migrate/start")
    async def migrate_start(image_id: str, budget: int | None = None):
        chunk = max(1, budget // BLOCK) if budget else 64
        return mig.start_migration(image_id, chunk=chunk)

    @app.post("/api/images/{image_id}/migrate/step")
    async def migrate_step(image_id: str, budget: int | None = None,
                           fault_bytes: int | None = None,
                           hard_stop: bool = False):
        try:
            return mig.migrate_step(image_id, budget=budget,
                                    fault_after_bytes=fault_bytes,
                                    hard_stop=hard_stop)
        except ForcedStop as exc:
            return JSONResponse(
                {"stopped": True, "detail": str(exc), "status": mig.status(image_id)},
                status_code=503)

    @app.post("/api/images/{image_id}/migrate/pause")
    async def migrate_pause(image_id: str):
        return mig.pause(image_id)

    @app.post("/api/images/{image_id}/migrate/resume")
    async def migrate_resume(image_id: str):
        return mig.resume(image_id)

    @app.get("/api/images/{image_id}/blocks/{b}")
    async def read_block(image_id: str, b: int):
        return Response(content=mig.read_block(image_id, b),
                        media_type="application/octet-stream")

    @app.put("/api/images/{image_id}/blocks/{b}")
    async def write_block(image_id: str, b: int, request: Request,
                          fault_bytes: int | None = None,
                          fault_target: str = "data",
                          hard_stop: bool = False):
        body = await request.body()
        if len(body) != BLOCK:
            raise EngineError("block must be exactly 4096 bytes",
                              code="bad_block", status=422)
        try:
            return mig.write_block(image_id, b, body, fault_after_bytes=fault_bytes,
                                   fault_target=fault_target, hard_stop=hard_stop)
        except ForcedStop as exc:
            return JSONResponse(
                {"stopped": True, "detail": str(exc), "status": mig.status(image_id)},
                status_code=503)

    @app.post("/api/images/{image_id}/index/build")
    async def build_index(image_id: str, fault_bytes: int | None = None,
                          hard_stop: bool = False):
        try:
            return mig.build_index(image_id, fault_after_bytes=fault_bytes,
                                   hard_stop=hard_stop)
        except ForcedStop as exc:
            return JSONResponse(
                {"stopped": True, "detail": str(exc), "status": mig.status(image_id)},
                status_code=503)

    @app.get("/api/images/{image_id}/triggers/{t}")
    async def locate_trigger(image_id: str, t: int):
        return mig.locate_trigger(image_id, t)

    @app.get("/api/images/{image_id}/download")
    async def download(image_id: str):
        plan = mig.plan(image_id)
        stream = mig.stream(image_id)

        def body():
            try:
                yield from stream
            finally:
                stream.close()

        return StreamingResponse(
            body(), media_type="application/octet-stream",
            headers={"Content-Length": str(plan.blocks * BLOCK),
                     "Content-Disposition": f'attachment; filename="{image_id}.img"'})

    @app.delete("/api/images/{image_id}")
    async def delete(image_id: str):
        _check_id(image_id)
        mig.delete(image_id)
        return {"deleted": image_id}

    return app


def _pwrite_all(fd: int, data: bytes, off: int) -> None:
    view = memoryview(data)
    pos = 0
    while pos < len(view):
        n = os.pwrite(fd, view[pos:], off + pos)
        if n <= 0:
            raise OSError("pwrite returned 0")
        pos += n


app = create_app()
