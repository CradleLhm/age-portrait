import asyncio
import logging
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Annotated
from uuid import uuid4

from fastapi import BackgroundTasks, FastAPI, File, Request, UploadFile
from fastapi.exception_handlers import http_exception_handler, request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.exceptions import HTTPException as StarletteHTTPException

TARGET_AGES = (15, 25, 35, 45, 55, 65)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 24_000_000
PREVIEW_SIZE = (768, 768)
TASK_TTL = 15 * 60
MAX_TASKS = 16
NO_STORE = {"Cache-Control": "no-store"}
FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
logger = logging.getLogger(__name__)


@dataclass
class Task:
    status: str = "queued"
    results: dict[int, bytes] = field(default_factory=dict)
    expires_at: float | None = None


tasks: dict[str, Task] = {}
tasks_lock = Lock()


def remove_expired_tasks(now: float) -> None:
    # The caller holds tasks_lock.
    expired = [key for key, task in tasks.items() if task.expires_at is not None and task.expires_at <= now]
    for key in expired:
        del tasks[key]


async def sweep_expired_tasks() -> None:
    while True:
        await asyncio.sleep(60)
        with tasks_lock:
            remove_expired_tasks(monotonic())


@asynccontextmanager
async def lifespan(_app: FastAPI):
    sweeper = asyncio.create_task(sweep_expired_tasks())
    try:
        yield
    finally:
        sweeper.cancel()
        with suppress(asyncio.CancelledError):
            await sweeper
        with tasks_lock:
            tasks.clear()


app = FastAPI(title="Age Portrait", lifespan=lifespan)


def task_error(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code, headers=NO_STORE)


def invalid_image() -> JSONResponse:
    return task_error(422, "INVALID_IMAGE", "请选择一张可读取的 JPG 或 PNG 照片。")


@app.exception_handler(RequestValidationError)
async def invalid_form(request: Request, error: RequestValidationError) -> Response:
    if request.url.path == "/api/generate":
        return invalid_image()
    return await request_validation_exception_handler(request, error)


@app.exception_handler(StarletteHTTPException)
async def invalid_multipart(request: Request, error: StarletteHTTPException) -> Response:
    if request.url.path == "/api/generate" and error.status_code == 400:
        return task_error(400, "INVALID_IMAGE", "无法读取上传表单，请重新选择照片。")
    return await http_exception_handler(request, error)


def make_placeholder_results(image: Image.Image) -> dict[int, bytes]:
    # The mock uses one metadata-free PNG. A model adapter can return distinct bytes per age.
    with BytesIO() as output:
        image.save(output, format="PNG")
        return dict.fromkeys(TARGET_AGES, output.getvalue())


def run_task(task: Task, preview: Image.Image) -> None:
    with tasks_lock:
        task.status = "processing"
    try:
        result = make_placeholder_results(preview)
    except Exception:
        logger.exception("Placeholder image generation failed")
        with tasks_lock:
            task.status = "failed"
            task.expires_at = monotonic() + TASK_TTL
    else:
        with tasks_lock:
            task.results = result
            task.status = "completed"
            task.expires_at = monotonic() + TASK_TTL
    finally:
        preview.close()


@app.post("/api/generate", status_code=202)
def generate(
    background_tasks: BackgroundTasks,
    image: Annotated[list[UploadFile], File(min_length=1, max_length=1)],
) -> JSONResponse:
    data = image[0].file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        return task_error(413, "FILE_TOO_LARGE", "照片超过 10 MB，请压缩后重试。")

    try:
        with Image.open(BytesIO(data), formats=("JPEG", "PNG")) as source:
            if source.width * source.height > MAX_IMAGE_PIXELS:
                return task_error(413, "IMAGE_TOO_LARGE", "照片超过 2400 万像素，请缩小后重试。")
            oriented = ImageOps.exif_transpose(source)
            try:
                oriented.thumbnail(PREVIEW_SIZE)
                preview = oriented.convert("RGB")
                preview.info.clear()
            finally:
                oriented.close()
    except Image.DecompressionBombError:
        return task_error(413, "IMAGE_TOO_LARGE", "照片超过 2400 万像素，请缩小后重试。")
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        return invalid_image()

    task_id = uuid4().hex
    task = Task()
    with tasks_lock:
        remove_expired_tasks(monotonic())
        if len(tasks) >= MAX_TASKS:
            oldest_finished = next((key for key, item in tasks.items() if item.expires_at is not None), None)
            if oldest_finished is None:
                preview.close()
                return task_error(503, "SERVER_BUSY", "服务正在处理其他照片，请稍后再试。")
            del tasks[oldest_finished]
        tasks[task_id] = task

    background_tasks.add_task(run_task, task, preview)
    return JSONResponse({"task_id": task_id, "status": "queued"}, 202, headers=NO_STORE)


@app.get("/api/tasks/{task_id}")
def get_task(task_id: str) -> JSONResponse:
    with tasks_lock:
        remove_expired_tasks(monotonic())
        task = tasks.get(task_id)
        if task is None:
            return task_error(404, "TASK_NOT_FOUND", "任务不存在或已过期，请重新生成。")

        body: dict[str, object] = {"task_id": task_id, "status": task.status}
        if task.status == "completed":
            body["placeholder"] = True
            body["results"] = [{"age": age, "url": f"/results/{task_id}/{age}.png"} for age in TARGET_AGES]
        elif task.status == "failed":
            body["error"] = {"code": "INFERENCE_FAILED", "message": "未能生成预览，请重试。"}

    return JSONResponse(body, headers=NO_STORE)


@app.get("/results/{task_id}/{age}.png")
def get_result(task_id: str, age: int) -> Response:
    with tasks_lock:
        remove_expired_tasks(monotonic())
        task = tasks.get(task_id)
        image = task.results.get(age) if task else None

    if image is None:
        return task_error(404, "RESULT_NOT_FOUND", "该结果暂不可用或已过期。")
    return Response(image, media_type="image/png", headers=NO_STORE)


app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
