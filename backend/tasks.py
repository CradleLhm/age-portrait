import asyncio
import logging
import secrets
from dataclasses import dataclass
from io import BytesIO
from time import monotonic
from zipfile import ZIP_STORED, ZipFile

from PIL import Image
from starlette.concurrency import run_in_threadpool

from model import TARGET_AGES, PortraitError, PortraitGenerator

MAX_IN_FLIGHT = 4
RESULT_TTL_SECONDS = 30 * 60
MAX_TASKS = 64
MAX_RESULT_BYTES = 160 * 1024 * 1024
RESULT_FILES = tuple(f"{age}.png" for age in TARGET_AGES)

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class Task:
    status: str = "queued"
    archive: bytes | None = None
    expires_at: float | None = None
    elapsed_seconds: float | None = None
    error_code: str | None = None
    error_message: str | None = None

    def payload(self, task_id: str) -> dict:
        result = {"task_id": task_id, "status": self.status}
        if self.status == "completed":
            base = f"/results/{task_id}"
            result.update(
                results=[
                    {"age": age, "url": f"{base}/{age}.png", "download_url": f"{base}/{age}.png?download=1"}
                    for age in TARGET_AGES
                ],
                zip_url=f"{base}/ages.zip",
                elapsed_seconds=self.elapsed_seconds,
            )
        if self.status == "failed":
            result["error"] = {"code": self.error_code, "message": self.error_message}
        return result


class TaskStore:
    """One model worker and a bounded, process-local store for private results."""

    def __init__(self):
        self.generator = PortraitGenerator()
        self.records: dict[str, Task] = {}
        self.queue: asyncio.Queue[tuple[Task, Image.Image]] = asyncio.Queue(maxsize=MAX_IN_FLIGHT)
        self.in_flight = 0
        self.result_bytes = 0

    def reserve(self) -> bool:
        if self.in_flight >= MAX_IN_FLIGHT:
            return False
        self.in_flight += 1
        return True

    def release(self) -> None:
        self.in_flight -= 1

    def submit(self, image: Image.Image) -> str:
        self.prune()
        task_id = secrets.token_urlsafe(24)
        task = Task()
        self.records[task_id] = task
        self.queue.put_nowait((task, image))
        return task_id

    def lookup(self, task_id: str) -> Task | None:
        self.prune()
        return self.records.get(task_id)

    def forget(self, task_id: str) -> None:
        task = self.records.pop(task_id)
        self.result_bytes -= len(task.archive or b"")

    def prune(self) -> None:
        now = monotonic()
        for task_id, task in tuple(self.records.items()):
            if task.expires_at is not None and task.expires_at <= now:
                self.forget(task_id)
        while len(self.records) > MAX_TASKS or self.result_bytes > MAX_RESULT_BYTES:
            oldest_finished_id = next(
                task_id for task_id, task in self.records.items() if task.expires_at is not None
            )
            self.forget(oldest_finished_id)

    async def sweep(self) -> None:
        while True:
            await asyncio.sleep(30)
            self.prune()

    def generate_archive(self, image: Image.Image) -> bytes:
        with image:
            portraits = self.generator.generate_ages(image)
        buffer = BytesIO()
        try:
            with ZipFile(buffer, "w", compression=ZIP_STORED) as archive:
                for age, filename in zip(TARGET_AGES, RESULT_FILES, strict=True):
                    with archive.open(filename, "w") as file:
                        portraits[age].save(file, format="PNG")
            return buffer.getvalue()
        finally:
            for portrait in portraits.values():
                portrait.close()

    async def work(self) -> None:
        while True:
            task, image = await self.queue.get()
            task.status = "processing"
            started = monotonic()
            try:
                task.archive = await run_in_threadpool(self.generate_archive, image)
                self.result_bytes += len(task.archive)
                task.elapsed_seconds = round(monotonic() - started, 2)
                task.status = "completed"
            except PortraitError as exc:
                if exc.code in {"MODEL_UNAVAILABLE", "INFERENCE_FAILED"}:
                    logger.exception("Portrait generation failed: %s", exc.code)
                task.status = "failed"
                task.error_code, task.error_message = exc.code, exc.message
            except Exception:
                logger.exception("Unexpected portrait generation error")
                failure = PortraitError("INFERENCE_FAILED")
                task.status = "failed"
                task.error_code, task.error_message = failure.code, failure.message
            finally:
                task.expires_at = monotonic() + RESULT_TTL_SECONDS
                self.release()
                self.queue.task_done()
                self.prune()

    def close(self) -> None:
        while not self.queue.empty():
            _, image = self.queue.get_nowait()
            image.close()
            self.queue.task_done()
        self.records.clear()
        self.result_bytes = 0
