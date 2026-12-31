"""纯函数渲染管线与批量导出后台线程的测试。"""

import os
import sys
import tempfile
import unittest
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
warnings.simplefilter("ignore", DeprecationWarning)

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.export_worker import BatchExportWorker  # noqa: E402
from engine.pipeline import apply_pipeline  # noqa: E402


def identity_params():
    return {
        "adjust": [0, 0, 0, 0, 0],
        "tones": [0, 0, 0, 0, 0],
        "local": [0, 0, 0, 0, 0],
        "filter": None,
        "hsl": [0] * 24,
        "wb_gains": None,
        "effects": [0, 50, 50, 0, 2, 0],
        "extra": None,
    }


class PipelineTest(unittest.TestCase):
    def test_identity_keeps_pixels(self):
        img = Image.new("RGB", (32, 24), (90, 120, 150))
        out = apply_pipeline(img, identity_params())
        self.assertTrue(np.array_equal(np.asarray(img), np.asarray(out)))

    def test_local_mask_only_changes_masked_area(self):
        img = Image.new("RGB", (40, 20), (100, 100, 100))
        params = identity_params()
        params["local"] = [80, 0, 0, 0, 0]
        mask = np.zeros((20, 40), dtype=np.float32)
        mask[:, 20:] = 1.0
        out = np.asarray(apply_pipeline(img, params, mask=mask))
        self.assertTrue(np.array_equal(out[:, :20], np.asarray(img)[:, :20]))
        self.assertFalse(np.array_equal(out[:, 20:], np.asarray(img)[:, 20:]))

    def test_global_adjustment_changes_pixels(self):
        img = Image.new("RGB", (32, 24), (100, 100, 100))
        params = identity_params()
        params["adjust"][0] = 60
        out = np.asarray(apply_pipeline(img, params))
        self.assertGreater(int(out.mean()), 100)


class UniquePathTest(unittest.TestCase):
    def test_unique_path_adds_index(self):
        from app.main_window import MainWindow
        with tempfile.TemporaryDirectory() as tmp:
            base = os.path.join(tmp, "photo_aurora.jpg")
            open(base, "wb").close()
            first = MainWindow._unique_path(base)
            self.assertEqual(os.path.basename(first), "photo_aurora_1.jpg")
            open(first, "wb").close()
            second = MainWindow._unique_path(base, {os.path.normcase(first)})
            self.assertEqual(os.path.basename(second), "photo_aurora_2.jpg")


class BatchExportWorkerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src = os.path.join(self.tmp.name, "src")
        self.out = os.path.join(self.tmp.name, "out")
        os.makedirs(self.src)
        os.makedirs(self.out)
        for name, color in (("a.jpg", (200, 80, 80)), ("b.png", (80, 200, 80))):
            Image.new("RGB", (24, 16), color).save(os.path.join(self.src, name))
        self.jobs = []
        for name in ("a.jpg", "b.png"):
            stem, ext = os.path.splitext(name)
            self.jobs.append([
                os.path.join(self.src, name),
                os.path.join(self.out, f"{stem}_aurora{ext}"),
            ])

    def tearDown(self):
        self.tmp.cleanup()

    def test_processes_all_jobs_and_reports(self):
        params = identity_params()
        params["adjust"][0] = 30
        captured = []
        worker = BatchExportWorker(self.jobs, params, None, 90, False, 0)
        worker.finishedWithSummary.connect(lambda *args: captured.append(args))
        worker.run()
        self.assertEqual(len(captured), 1)
        ok, total, fails, canceled = captured[0]
        self.assertEqual((ok, total, fails, canceled), (2, 2, [], False))
        for _src, dst in self.jobs:
            self.assertTrue(os.path.isfile(dst), dst)
            with Image.open(dst) as img:
                self.assertEqual(img.size, (24, 16))

    def test_failure_recorded_for_missing_file(self):
        jobs = [self.jobs[0], [os.path.join(self.src, "missing.jpg"),
                               os.path.join(self.out, "missing_aurora.jpg")]]
        captured = []
        worker = BatchExportWorker(jobs, identity_params(), None, 90, False, 0)
        worker.finishedWithSummary.connect(lambda *args: captured.append(args))
        worker.run()
        ok, _total, fails, canceled = captured[0]
        self.assertEqual(ok, 1)
        self.assertEqual(len(fails), 1)
        self.assertFalse(canceled)

    def test_cancel_stops_before_processing(self):
        captured = []
        worker = BatchExportWorker(self.jobs, identity_params(), None, 90, False, 0)
        worker.finishedWithSummary.connect(lambda *args: captured.append(args))
        worker.cancel()
        worker.run()
        ok, _total, fails, canceled = captured[0]
        self.assertEqual((ok, fails, canceled), (0, [], True))
        for _src, dst in self.jobs:
            self.assertFalse(os.path.exists(dst))


if __name__ == "__main__":
    unittest.main()
