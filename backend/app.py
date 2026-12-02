import asyncio
import mimetypes
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from model import PortraitError

from .tasks import RESULT_FILES, TaskStore
from .uploads import UploadTooLarge, read_portrait

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"
PRIVATE_HEADERS = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer", "X-Content-Type-Options": "nosniff"}
mimetypes.add_type("image/webp", ".webp")


@asynccontextmanager
async def lifespan(app: FastAPI):
    store = TaskStore()
    app.state.tasks = store
    worker = asyncio.create_task(store.work())
    sweeper = asyncio.create_task(store.sweep())
    try:
        yield
    finally:
        store.stop()
        sweeper.cancel()
        try:
            await worker
        finally:
            await asyncio.gather(sweeper, return_exceptions=True)
            store.close()


app = FastAPI(title="Age Portrait", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


def error(status: int, code: str, message: str, **headers: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status, headers=PRIVATE_HEADERS | headers)


def task_not_found() -> JSONResponse:
    return error(404, "TASK_NOT_FOUND", "生成结果已失效或无法找到，请重新上传照片。")


@app.post("/api/generate")
async def generate(request: Request) -> JSONResponse:
    store = request.app.state.tasks
    if not store.reserve():
        return error(429, "QUEUE_FULL", "当前生成队列已满，请稍后再试。", **{"Retry-After": "3"})

    submitted = False
    image = None
    try:
        image = await read_portrait(request)
        task_id = store.submit(image)
        submitted = True
    except UploadTooLarge:
        return error(413, "FILE_TOO_LARGE", "请选择不超过 10 MB 的 JPG 或 PNG 图片。")
    except PortraitError as exc:
        return error(400, exc.code, exc.message)
    finally:
        if not submitted:
            if image is not None:
                image.close()
            store.release()

    return JSONResponse({"task_id": task_id, "status": "queued"}, 202, headers=PRIVATE_HEADERS)


@app.get("/api/tasks/{task_id}")
async def task_status(task_id: str, request: Request) -> JSONResponse:
    task = request.app.state.tasks.lookup(task_id)
    if task is None:
        return task_not_found()
    return JSONResponse(task.payload(task_id), headers=PRIVATE_HEADERS)


@app.get("/results/{task_id}/{filename}")
async def download_result(task_id: str, filename: str, request: Request) -> Response:
    task = request.app.state.tasks.lookup(task_id)
    if task is None or task.archive is None:
        return task_not_found()

    if filename == "ages.zip":
        return Response(
            task.archive, media_type="application/zip",
            headers=PRIVATE_HEADERS | {"Content-Disposition": 'attachment; filename="age-portrait.zip"'},
        )
    if filename not in RESULT_FILES:
        return task_not_found()

    with ZipFile(BytesIO(task.archive)) as archive:
        contents = archive.read(filename)
    headers = PRIVATE_HEADERS.copy()
    if request.query_params.get("download") == "1":
        headers["Content-Disposition"] = f'attachment; filename="age-{filename}"'
    return Response(contents, media_type="image/png", headers=headers)


app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
