import threading
import time
import unittest
from concurrent.futures import CancelledError
from unittest.mock import Mock, patch

from visualgendock.jobs import JobQueue


class JobQueueTests(unittest.TestCase):
    def setUp(self):
        self.queue = JobQueue(history_limit=2)
        self.addCleanup(self.queue.close)

    def wait_for(self, job_id, status):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            record = self.queue.get(job_id)
            if record and record["status"] == status:
                return record
            time.sleep(0.01)
        self.fail(f"Job {job_id} did not reach {status}: {self.queue.get(job_id)}")

    def test_serial_dispatch_and_cancel_before_start(self):
        start = threading.Event()
        release = threading.Event()

        def generate(request, progress, cancel):
            start.set()
            if not release.wait(3):
                raise TimeoutError("The test did not release the first job")
            progress(60, "Working")
            progress(40, "Finishing")
            return request["output"]

        with (
            patch("visualgendock.video.generate", side_effect=generate) as video,
            patch("visualgendock.images.generate") as image,
        ):
            request = {"mode": "txt2vid", "output": "first.mp4"}
            first = self.queue.submit(request)
            try:
                self.assertTrue(start.wait(3))
                request["output"] = "changed.mp4"
                second = self.queue.submit({"mode": "txt2img", "output": "second.png"})
                records = self.queue.snapshot()
                self.assertEqual(
                    [(entry["id"], entry["status"]) for entry in records],
                    [(second, "queued"), (first, "running")],
                )
                records[0]["status"] = "mutated"
                self.assertEqual(self.queue.get(second)["status"], "queued")
                self.assertTrue(self.queue.cancel(second))
                self.assertEqual(self.queue.get(second)["status"], "cancelled")
            finally:
                release.set()

            completed = self.wait_for(first, "succeeded")
            self.assertEqual(completed["output"], "first.mp4")
            self.assertEqual(completed["progress"], 100)
            self.assertIsNotNone(completed["finished_at"])
            self.assertIsNone(completed["error"])
            video.assert_called_once()
            image.assert_not_called()

    def test_running_cancel_uses_event_and_preserves_status(self):
        started = threading.Event()
        release = threading.Event()

        def generate(_request, progress, cancel):
            progress(20, "Working")
            started.set()
            if not cancel.wait(3) or not release.wait(3):
                raise TimeoutError("The test did not complete cancellation")
            progress(90, "Cleaning")
            raise CancelledError

        with patch("visualgendock.video.generate", side_effect=generate):
            job_id = self.queue.submit({"mode": "txt2vid"})
            try:
                self.assertTrue(started.wait(3))
                self.assertTrue(self.queue.cancel(job_id))
                self.assertFalse(self.queue.cancel(job_id))
                self.assertEqual(self.queue.get(job_id)["status"], "cancelling")
            finally:
                release.set()
            cancelled = self.wait_for(job_id, "cancelled")
            self.assertEqual(cancelled["progress"], 20)
            self.assertIsNone(cancelled["error"])

    def test_failure_is_reported_and_history_is_bounded(self):
        with (
            patch(
                "visualgendock.video.generate",
                side_effect=RuntimeError("Encoder failed"),
            ),
            patch("visualgendock.images.generate", return_value="image.png") as image,
        ):
            failed = self.queue.submit({"mode": "img2vid"})
            self.assertEqual(self.wait_for(failed, "failed")["error"], "Encoder failed")
            succeeding = self.queue.submit({"mode": "inpaint"})
            self.wait_for(succeeding, "succeeded")
            newest = self.queue.submit({"mode": "txt2img"})
            self.wait_for(newest, "succeeded")

        self.assertEqual([entry["id"] for entry in self.queue.snapshot()], [newest, succeeding])
        self.assertIsNone(self.queue.get(failed))
        self.assertFalse(self.queue.cancel(failed))
        self.assertEqual(image.call_count, 2)

    def test_close_cancels_work_and_rejects_new_requests(self):
        started = threading.Event()

        def generate(_request, _progress, cancel):
            started.set()
            if not cancel.wait(3):
                raise TimeoutError("The job never received its cancellation event")
            raise InterruptedError("Cancelled")

        with (
            patch("visualgendock.video.generate", side_effect=generate),
            patch("visualgendock.images.generate", new_callable=Mock) as image,
        ):
            running = self.queue.submit({"mode": "img2vid"})
            self.assertTrue(started.wait(3))
            waiting = self.queue.submit({"mode": "img2img"})
            self.queue.close(wait=False)
            self.wait_for(running, "cancelled")
            self.wait_for(waiting, "cancelled")
            image.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            self.queue.submit({"mode": "txt2vid"})
