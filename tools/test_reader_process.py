# ruff: noqa: E402
"""Check the offline host and its disposable Windows transport. No actual OCR calls."""

import ast
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
from mip import reader, reader_assets as files, reader_process as job


class Storage(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.scripts = self.root / "engine/mip"
        self.scripts.mkdir(parents=True)
        self.folder = self.root / "models/reader"
        self.folder.mkdir(parents=True)
        self.manifest = self.root / "Config/reader-weights.json"
        self.manifest.parent.mkdir()
        self.manifest.write_bytes((ROOT / "Config/reader-weights.json").read_bytes())
        switch = patch.object(files, "ROOT", self.root)
        switch.start()
        self.addCleanup(switch.stop)

    def test_import_does_not_start_runtime(self):
        # Other tests in a shared discovery process may already use OpenCV.
        code = """
import sys
sys.path.insert(0, sys.argv[1])
from mip import reader
if set(sys.modules).intersection({'cv2', 'numpy', 'onnxruntime', 'torch'}):
    raise SystemExit('Native engines were loaded on importing reader')
if any(k.startswith('_mip_reader.') for k in sys.modules):
    raise SystemExit('The worker started during import')
"""
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-X", "utf8", "-c", code, str(ROOT / "engine")],
            capture_output=True,
            timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_manifest(self):
        data = self.manifest.read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(sha256(data).hexdigest(), files.MANIFEST)
        spec = json.loads(data)
        self.assertEqual(set(spec), {"recognizer", "alphabet"})
        for key, name, size, digest in [
            ("recognizer", "inference.onnx", 7887627, files.WEIGHTS),
            ("alphabet", "inference.yml", 4538, files.ALPHABET),
        ]:
            row = spec[key]
            self.assertEqual((row["name"], row["bytes"], row["sha256"]), (name, size, digest))
            self.assertEqual(row["license"], "apache-2.0")
            self.assertEqual(
                row["url"],
                "https://huggingface.co/" + files.MODEL + "/resolve/" + files.REVISION + "/" + name,
            )

    def test_unavailable_assets_cannot_launch(self):
        with patch.object(
            job, "_exchange", side_effect=AssertionError("unexpected process")
        ) as launch:
            with self.assertRaises(files.Refused) as exc:
                job.run(b"empty", None, time.monotonic() + 2)
            self.assertEqual(exc.exception.args[0], "unavailable")
            launch.assert_not_called()
        self.folder.rmdir()
        with self.assertRaises(files.Refused) as exc:
            files.assets()
        self.assertEqual(exc.exception.args, ("unavailable", "weights_unavailable"))

    def test_stale_data(self):
        for name in ("inference.onnx", "inference.yml"):
            (self.folder / name).write_bytes(b"test placeholder")
        with self.assertRaises(files.Refused) as exc:
            files.assets()
        self.assertEqual(exc.exception.args[1], "weights_digest")
        for injection in ("reader_worker.py", "json.py", "sitecustomize.py", "extra.pth", "x.dll"):
            item = self.folder / injection
            item.write_bytes(b"Not a runtime input")
            with self.assertRaises(files.Refused) as exc:
                files.assets()
            self.assertEqual(exc.exception.args[1], "weights_contents")
            item.unlink()

    def test_modified_manifest(self):
        self.manifest.write_bytes(b"{}")
        with self.assertRaises(files.Refused):
            files.assets()

    def test_program_is_fixed_and_crlf_is_portable(self):
        for name, digest in job.SOURCES:
            source = (ROOT / "engine/mip" / (name + ".py")).read_bytes().replace(b"\r\n", b"\n")
            self.assertEqual(sha256(source).hexdigest(), digest)
            (self.scripts / (name + ".py")).write_bytes(source.replace(b"\n", b"\r\n"))
        chunks = job.program()
        self.assertEqual(len(chunks), len(job.SOURCES))
        for source in chunks:
            self.assertNotIn(b"sys.path.insert", source)
            self.assertNotIn(b"Logs/", source)
        # Additional modules and bytecode in the directory are not worker inputs.
        (self.scripts / "sitecustomize.py").write_bytes(b"raise AssertionError")
        (self.scripts / "reader_worker.pyc").write_bytes(b"test")
        self.assertEqual(job.program(), chunks)
        (self.scripts / "reader_worker.py").write_bytes(b"raise AssertionError")
        with self.assertRaises(files.Refused) as exc:
            job.program()
        self.assertEqual(exc.exception.args[1], "code_digest")

    def test_interpreter_is_not_a_parameter(self):
        directory = self.root / "engine/python"
        directory.mkdir()
        (directory / "python.exe").write_bytes(b"No executable")
        with self.assertRaises(files.Refused):
            job._interpreter()
        with self.assertRaises(TypeError):
            reader.observe("x", "0" * 64, {}, package="elsewhere")
        with self.assertRaises(TypeError):
            reader.observe("x", "0" * 64, {}, cache={})

    def test_no_network_client_or_model_import_on_host(self):
        forbidden = {"requests", "socket", "urllib", "http", "torch", "huggingface_hub"}
        for path in (ROOT / "engine/mip").glob("reader*.py"):
            tree = ast.parse(path.read_bytes())
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [entry.name for entry in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                self.assertFalse({name.split(".")[0] for name in names} & forbidden)


@unittest.skipUnless(
    sys.platform == "win32" and sys.version_info[:2] == (3, 12), "Windows embedded Python"
)
class Transport(unittest.TestCase):
    def dispatch(self, chunks=(), stop=None, timeout=4):
        return job._exchange(Path(sys.executable), chunks, stop, time.monotonic() + timeout)

    def test_environment_ignores_foreign_path(self):
        script = (
            "import sys, os; print(int(sys.flags.isolated), int(sys.dont_write_bytecode), "
            "os.environ['CUDA_VISIBLE_DEVICES'],os.environ['OMP_NUM_THREADS'],"
            "int('PYTHONPATH' in os.environ), int('' in sys.path))"
        )
        with patch.dict(os.environ, {"PYTHONPATH": str(ROOT)}), patch.object(job, "_BOOT", script):
            self.assertEqual(self.dispatch().strip(), b"1 1 -1 1 0 0")

    def test_process_cancel_timeout_and_slot_reuse(self):
        start = time.monotonic()
        with patch.object(job, "_BOOT", "import time; time.sleep(8)"):
            with self.assertRaises(files.Refused) as exc:
                self.dispatch([b"x" * 200000], stop=lambda: time.monotonic() - start > 0.18)
            self.assertEqual(exc.exception.args, ("cancelled", "stop_requested"))
            with self.assertRaises(files.Refused) as exc:
                self.dispatch([b"x" * 200000], timeout=0.2)
            self.assertEqual(exc.exception.args, ("deferred", "timeout"))
        self.assertLess(time.monotonic() - start, 3.0)
        with patch.object(job, "_BOOT", 'print("released")'):
            self.assertEqual(self.dispatch().strip(), b"released")

    def test_attachment_refused_cannot_leave_an_idle_child(self):
        start = time.monotonic()
        with (
            patch.object(job, "_BOOT", "import time; time.sleep(4)"),
            patch.object(job, "_attach", return_value=False),
        ):
            with self.assertRaises(files.Refused) as exc:
                self.dispatch()
            self.assertEqual(exc.exception.args, ("unavailable", "worker_isolation"))
        self.assertLess(time.monotonic() - start, 2.0)

    def test_wrong_code_never_executes(self):
        # The real bootstrap should reject a harmless different file before running its code.
        with self.assertRaises(files.Refused) as exc:
            self.dispatch([b'print("hello")\nraise SystemExit(0)\n'])
        self.assertEqual(exc.exception.args[1], "worker_failed")

    def test_busy_slot(self):
        k = ctypes.WinDLL("kernel32", winmode=0x800)
        k.CreateJobObjectW.restype = ctypes.c_void_p
        handle = ctypes.c_void_p(k.CreateJobObjectW(None, r"Local\MIP-Offline-Reader-RU"))
        self.assertTrue(handle)
        try:
            with self.assertRaises(files.Refused) as exc:
                self.dispatch()
            self.assertEqual(exc.exception.args, ("deferred", "busy"))
        finally:
            k.CloseHandle(handle)

    def test_early_reply_during_pipe_write(self):
        with patch.object(job, "_BOOT", 'print("deferred")'):
            self.assertEqual(self.dispatch([b"X" * 1000000]).strip(), b"deferred")

    def test_worker_bootstrap_without_image_or_weights(self):
        # Invalid bytes stop the worker at image decoding, before either recognizer.
        out = self.dispatch([*job.program(), b"bad png", b"bad model", b"bad table"], timeout=10)
        value = json.loads(out)
        self.assertIn(value["status"], ("deferred", "unavailable"))
        self.assertEqual(value["schema"], "local-text/v1")
        self.assertNotIn("text", value)
        self.assertNotIn("lines", value)


@unittest.skipUnless(sys.platform == "win32", "Windows CPU worker")
class Wire(unittest.TestCase):
    """Use a synthetic page and deterministic doubles for both OCR engines."""

    def setUp(self):
        from io import BytesIO
        from PIL import Image
        from mip import reader_system, reader_splice, reader_worker, reader_evidence

        self.worker = reader_worker
        self.system = reader_system
        self.splice = reader_splice
        self.evidence = reader_evidence
        raw = BytesIO()
        Image.new("L", (160, 120), 240).save(raw, format="PNG")
        self.image = raw.getvalue()
        self.cls = patch.object(reader_worker, "Reader")
        self.engine = self.cls.start()
        self.addCleanup(self.cls.stop)
        self.engine.return_value.version = "1.24.4"
        self.engine.return_value.predict.return_value = dict(
            text="ЭТО ВОДА.", ctc_mean=0.98, ctc_min=0.91
        )
        box = [10, 20, 70, 38]
        native = dict(
            language="ru",
            lines=[dict(box=box, words=[dict(box=box, text="ЭТО ВОДА.")], text="ЭТО ВОДА.")],
        )
        for name, result in (
            ("detect", [dict(method="halo", box=box)]),
            ("check", None),
            ("recognize", native),
            ("recognize_lines", ["ЭТО ВОДА."]),
            ("add_page_evidence", None),
        ):
            shim = patch.object(reader_worker, name, return_value=result)
            shim.start()
            self.addCleanup(shim.stop)

    def test_synthetic_wire_from_worker_to_panel(self):
        previous_runtime = sys.modules.get("onnxruntime")

        def audit(gray, lines, blocks, *, recognize, predict, check):
            self.assertFalse(gray.flags.writeable)
            self.assertEqual(lines[0]["id"], "l000")
            self.assertEqual(blocks[0]["line_ids"], ["l000"])
            self.assertIs(predict, self.engine.return_value.predict)
            self.assertIs(recognize, self.worker.recognize)
            lines.clear()
            blocks.clear()
            return []

        with patch.object(self.splice, "audit", side_effect=audit) as plugin:
            raw = self.worker.process(self.image, b"test", b"test")
            plugin.assert_called_once()
        self.assertEqual(raw["status"], "ok")
        self.assertEqual(raw["splice"], dict(version="splice-ru/1", status="ok", rows=[]))
        sha = sha256(self.image).hexdigest()
        box = [1, 1, 82, 118]
        key = "p-" + self.evidence._fingerprint([sha, box])[:20]
        layout = self.evidence.geometry(
            dict(
                version="scene-layout-1",
                source=sha,
                panels=[dict(id=key, rect=box, method="detector")],
            ),
            sha,
            [160, 120],
        )
        result = self.evidence._review(json.dumps(raw).encode(), layout)
        self.assertEqual(result["signals"][0]["panel"], key)
        self.assertEqual(result["signals"][0]["concept"], "water")
        self.assertFalse(result["signals"][0]["allow_automatic_action"])
        self.assertEqual(self.engine.return_value.predict.call_count, 2)
        self.assertIs(previous_runtime, sys.modules.get("onnxruntime"))

    def test_missing_language_does_not_start_other_engine(self):
        self.worker.recognize.side_effect = self.system.LanguageUnavailable
        result = self.worker.process(self.image, b"test", b"test")
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["reason"], "language_unavailable")
        self.assertNotIn("lines", result)
        self.engine.assert_not_called()

    def test_rejected_non_russian_pack(self):
        self.worker.recognize.return_value = dict(language="en-US", lines=[])
        result = self.worker.process(self.image, b"test", b"test")
        self.assertEqual(result["reason"], "language_unavailable")
        self.engine.assert_not_called()

    def test_budget_and_interrupt_in_optional_splice(self):
        for error, state in ((self.system.Deferred, "deferred"), (InterruptedError, "cancelled")):
            with patch.object(self.splice, "audit", side_effect=error):
                raw = self.worker.process(self.image, b"test", b"test")
                self.assertEqual(raw["status"], state)
                self.assertNotIn("lines", raw)

    def test_missing_optional_check_keeps_original_evidence(self):
        with patch.object(self.splice, "audit", side_effect=RuntimeError("test")):
            raw = self.worker.process(self.image, b"test", b"test")
            self.assertEqual(raw["status"], "ok")
            self.assertEqual(raw["splice"]["status"], "unavailable")
            self.assertEqual(len(raw["lines"]), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
