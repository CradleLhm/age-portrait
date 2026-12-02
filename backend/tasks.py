import asyncio
import logging
import os
import secrets
from dataclasses import dataclass, field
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
PACKAGING_QUEUE_LIMIT = 1
RESULT_FILES = tuple(f"{age}.png" for age in TARGET_AGES)
SCHEDULES = ("serial", "pipeline")
SCHEDULE_ENV = "AGE_PORTRAIT_SCHEDULE"
DEFAULT_SCHEDULE = "pipeline"
STAGE_TIMINGS = ("queue_seconds", "inference_seconds", "packaging_queue_seconds", "packaging_seconds")

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class Task:
    status: str = "queued"
    archive: bytes | None = None
    expires_at: float | None = None
    elapsed_seconds: float | None = None
    error_code: str | None = None
    error_message: str | None = None
    queued_at: float = field(default_factory=monotonic)
    started_at: float = 0.0
    timings: dict[str, float | None] = field(default_factory=lambda: dict.fromkeys(STAGE_TIMINGS))

    def payload(self, task_id: str) -> dict:
        result = {"task_id": task_id, "status": self.status, "timings": self.timings}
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

    def record(self, name: str, duration: float) -> None:
        self.timings[name] = round(duration, 6)


Portraits = dict[int, Image.Image]
PackagingJob = tuple[Task, Portraits, float]


class TaskStore:
    """One model worker with optional overlap between inference and CPU packaging."""

    def __init__(self, schedule: str | None = None):
        self.schedule = schedule if schedule is not None else os.environ.get(SCHEDULE_ENV, DEFAULT_SCHEDULE)
        if self.schedule not in SCHEDULES:
            raise ValueError(f"{SCHEDULE_ENV} must be one of {', '.join(SCHEDULES)}")
        self.generator = PortraitGenerator()
        self.records: dict[str, Task] = {}
        self.queue: asyncio.Queue[tuple[Task, Image.Image] | None] = asyncio.Queue(maxsize=MAX_IN_FLIGHT)
        self.packaging_queue: asyncio.Queue[PackagingJob | None] = asyncio.Queue(maxsize=PACKAGING_QUEUE_LIMIT)
        self.accepting = True
        self.in_flight = 0
        self.result_bytes = 0

    def reserve(self) -> bool:
        if not self.accepting or self.in_flight >= MAX_IN_FLIGHT:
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

    def generate_portraits(self, image: Image.Image) -> Portraits:
        try:
            return self.generator.generate_ages(image)
        finally:
            image.close()

    @staticmethod
    def package_portraits(portraits: Portraits) -> bytes:
        try:
            with BytesIO() as buffer:
                with ZipFile(buffer, "w", compression=ZIP_STORED) as archive:
                    for age, filename in zip(TARGET_AGES, RESULT_FILES, strict=True):
                        with archive.open(filename, "w") as file:
                            portraits[age].save(file, format="PNG")
                return buffer.getvalue()
        finally:
            for portrait in portraits.values():
                portrait.close()

    def fail(self, task: Task, exc: Exception) -> None:
        if isinstance(exc, PortraitError):
            failure = exc
            if exc.code in {"MODEL_UNAVAILABLE", "INFERENCE_FAILED"}:
                logger.exception("Portrait generation failed: %s", exc.code)
        else:
            logger.exception("Unexpected portrait generation error")
            failure = PortraitError("INFERENCE_FAILED")
        task.status = "failed"
        task.error_code, task.error_message = failure.code, failure.message

    def finish(self, task: Task) -> None:
        task.expires_at = monotonic() + RESULT_TTL_SECONDS
        self.release()
        self.prune()

    async def process_package(self, job: PackagingJob) -> None:
        task, portraits, ready_at = job
        started = monotonic()
        task.record("packaging_queue_seconds", started - ready_at)
        try:
            task.archive = await run_in_threadpool(self.package_portraits, portraits)
        except Exception as exc:
            self.fail(task, exc)
        else:
            self.result_bytes += len(task.archive)
            task.status = "completed"
        finally:
            finished = monotonic()
            task.record("packaging_seconds", finished - started)
            if task.status == "completed":
                task.elapsed_seconds = round(finished - task.started_at, 2)
            self.finish(task)

    async def work(self) -> None:
        if self.schedule == "serial":
            await self.inference_worker()
            return
        async with asyncio.TaskGroup() as workers:
            workers.create_task(self.packaging_worker())
            await self.inference_worker()
            await self.packaging_queue.put(None)

    async def inference_worker(self) -> None:
        while True:
            job = await self.queue.get()
            try:
                if job is None:
                    return
                await self.process_inference(*job)
            finally:
                self.queue.task_done()
                job = None

    async def process_inference(self, task: Task, image: Image.Image) -> None:
        task.status = "processing"
        task.started_at = monotonic()
        task.record("queue_seconds", task.started_at - task.queued_at)
        try:
            portraits = await run_in_threadpool(self.generate_portraits, image)
        except Exception as exc:
            task.record("inference_seconds", monotonic() - task.started_at)
            self.fail(task, exc)
            self.finish(task)
            return

        ready_at = monotonic()
        task.record("inference_seconds", ready_at - task.started_at)
        package = (task, portraits, ready_at)
        if self.schedule == "serial":
            await self.process_package(package)
        else:
            await self.packaging_queue.put(package)

    async def packaging_worker(self) -> None:
        while True:
            job = await self.packaging_queue.get()
            try:
                if job is None:
                    return
                await self.process_package(job)
            finally:
                self.packaging_queue.task_done()
                job = None

    def stop(self) -> None:
        """Discard queued uploads and let claimed work finish before shutdown."""
        self.accepting = False
        while not self.queue.empty():
            job = self.queue.get_nowait()
            if job is not None:
                _, image = job
                image.close()
                self.release()
            self.queue.task_done()
        self.queue.put_nowait(None)

    def close(self) -> None:
        self.records.clear()
        self.result_bytes = 0
