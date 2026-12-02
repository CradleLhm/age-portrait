import asyncio
from threading import Event
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from PIL import Image

from model import TARGET_AGES, PortraitError

from .tasks import MAX_IN_FLIGHT, PACKAGING_QUEUE_LIMIT, STAGE_TIMINGS, TaskStore


class PipelineTests(IsolatedAsyncioTestCase):
    async def test_blocked_packaging_overlaps_inference_and_applies_backpressure(self):
        timeout = 5
        packing_started = Event()
        release_packaging = Event()
        third_inference_finished = Event()
        inferred = []

        class FakeGenerator:
            def generate_ages(self, image):
                case = image.getpixel((0, 0))[0]
                inferred.append(case)
                if case == MAX_IN_FLIGHT:
                    raise PortraitError("NO_FACE")
                portraits = {age: Image.new("RGB", (2, 2)) for age in TARGET_AGES}
                if case == 3:
                    third_inference_finished.set()
                return portraits

        with patch("backend.tasks.PortraitGenerator", FakeGenerator):
            store = TaskStore("pipeline")
        real_package = store.package_portraits

        def blocking_package(portraits):
            packing_started.set()
            if not release_packaging.wait(timeout):
                for portrait in portraits.values():
                    portrait.close()
                raise TimeoutError("Test did not release the packaging worker")
            return real_package(portraits)

        with patch.object(store, "package_portraits", blocking_package):
            worker = asyncio.create_task(store.work())
            images = [Image.new("RGB", (2, 2), (index, 0, 0)) for index in range(1, MAX_IN_FLIGHT + 1)]
            try:
                task_ids = []
                for image in images:
                    self.assertTrue(store.reserve())
                    task_ids.append(store.submit(image))

                self.assertTrue(await asyncio.to_thread(packing_started.wait, timeout))
                self.assertTrue(await asyncio.to_thread(third_inference_finished.wait, timeout))
                self.assertEqual(inferred, [1, 2, 3])
                self.assertEqual(store.packaging_queue.qsize(), PACKAGING_QUEUE_LIMIT)
                self.assertEqual(store.lookup(task_ids[0]).status, "processing")
                self.assertEqual(store.lookup(task_ids[-1]).status, "queued")
                self.assertFalse(store.reserve())

                release_packaging.set()
                await asyncio.wait_for(store.queue.join(), timeout)
                await asyncio.wait_for(store.packaging_queue.join(), timeout)

                self.assertEqual(store.in_flight, 0)
                for task_id in task_ids[:-1]:
                    task = store.lookup(task_id)
                    self.assertEqual(task.status, "completed")
                    for key in STAGE_TIMINGS:
                        self.assertGreaterEqual(task.timings[key], 0)
                failed = store.lookup(task_ids[-1])
                self.assertEqual((failed.status, failed.error_code), ("failed", "NO_FACE"))
                self.assertIsNone(failed.timings["packaging_seconds"])
                for image in images:
                    with self.assertRaises(ValueError):
                        image.getpixel((0, 0))
            finally:
                release_packaging.set()
                store.stop()
                try:
                    await asyncio.wait_for(worker, timeout)
                finally:
                    store.close()
                    for image in images:
                        image.close()
