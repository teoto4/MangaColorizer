"""Platform unit tests are offline. Use --live to also run actual ONNX models."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))

from mip.contracts import Context, Module, Output, Request, execute
from mip.knowledge import Knowledge
from mip.runtime import Registry, Runtime, digest, local, fingerprint

LIVE = "--live" in sys.argv
if LIVE:
    sys.argv.remove("--live")


class Fixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = Knowledge(self.root / "knowledge.sqlite3")
        self.ctx = Context("book", self.db, Runtime(Registry(ROOT)))

    def test_decisions(self):
        args = ("book", "card", "hero")
        ai, user = dict(source="understanding"), dict(source="user")
        self.db.append(*args, {"hair": "red"}, ai)
        self.assertIsNone(self.db.get(*args, confirmed_only=True))
        with self.assertRaises(ValueError):
            self.db.append(*args, {}, ai, status="confirmed", expected=1)
        self.db.append(*args, {"hair": "brown"}, user, status="confirmed", expected=1)
        self.db.append(*args, {"hair": "blue"}, ai)
        self.assertEqual(self.db.get(*args, confirmed_only=True).value["hair"], "brown")
        self.assertEqual(self.db.get(*args, version=1).value["hair"], "red")
        self.assertIsNone(self.db.get("other", "card", "hero"))
        with self.assertRaises(ValueError):
            self.db.append(*args, {}, user, status="confirmed", expected=2)
        self.db.append(*args, {}, user, status="rejected", expected=3)
        self.assertIsNone(self.db.get(*args, confirmed_only=True))
        self.assertEqual(Knowledge(self.db.path).get(*args).number, 4)

    def test_recipe(self):
        class Probe:
            module, version = Module.FEEDBACK, "probe/1"

            def run(self, context, request):
                model = context.runtime.registry.resolve("mask").version()
                return Output("mask", {"pixels": 10}, (model,), (dict(name="example", version="2"),))

        request = Request("object", {"page": "page@1"}, {"point": [10, 4]}, 42)
        rev = execute(Probe(), self.ctx, request)
        row = self.db.get("book", "mask", "object", version=rev)
        self.assertEqual(row.status, "hypothesis")
        self.assertEqual(row.provenance["result_hash"], fingerprint(row.value))
        self.assertEqual(row.provenance["seed"], 42)
        self.assertEqual(row.provenance["adapters"][0]["version"], "2")
        self.assertEqual(len(row.provenance["models"][0]["files"]), 2)

    def test_registry(self):
        reg = self.ctx.runtime.registry
        rows = json.loads((ROOT / "artifacts.json").read_text("utf-8-sig"))
        self.assertEqual({w.path.name for m in reg.models.values() for w in m.weights},
                         {r["name"] for r in rows if r["kind"] == "model"})
        with self.assertRaises(ValueError):
            local(self.root, Path("../outside"))
        (self.root / "Config").mkdir()
        (self.root / "artifacts.json").write_text(json.dumps(rows))
        config = json.loads((ROOT / "Config/platform.json").read_text("utf8"))
        for key, bad in [("schema", 3), ("local_only", False), ("roles", {"layout": "no-such-model"})]:
            (self.root / "Config/platform.json").write_text(json.dumps(config | {key: bad}))
            with self.assertRaises(ValueError):
                Registry(self.root)

    def test_stage_cleanup(self):
        rt = self.ctx.runtime
        with patch("mip.runtime.digest", return_value="bad"), patch("mip.runtime.onnx_session") as load:
            with self.assertRaises(ValueError), rt.stage("layout"):
                self.fail("corrupt weights accepted")
            load.assert_not_called()
        with patch("mip.runtime.Model.verify"), patch("mip.runtime.onnx_session", return_value=object()):
            with self.assertRaisesRegex(RuntimeError, "current model"):
                with rt.stage("mask") as (_, sessions):
                    self.assertEqual(len(sessions), 2)
                    with rt.stage("layout"):
                        self.fail("nested stage allowed")
            self.assertEqual(sessions, [])
            with rt.stage("layout") as (_, active):
                self.assertEqual(len(active), 1)
            self.assertEqual(active, [])

    def test_legacy_provenance(self):
        from PIL import Image
        from mip.bridge import audit_png
        for folder in ("input", "Result", "Logs"):
            (self.root / folder).mkdir()
        page = self.root / "input/original.png"
        out = self.root / "Result/out.png"
        Image.new("L", (32, 32), 0).save(page)
        Image.new("RGB", (32, 32), "orange").save(out)
        (self.root / "artifacts.json").write_text("[]")
        job = dict(config=dict(mode="chapter", seed=4), source=str(page), output=str(out),
                   source_hash=digest(page), output_hash=digest(out), boxes=[[], []], artifacts="old")
        file = self.root / "Logs/run.json"
        file.write_text(json.dumps(job))
        metrics, evidence = audit_png(self.root, file)
        self.assertFalse(metrics["same_manifest"])
        self.assertIsNone(evidence["models"])
        self.assertEqual(metrics["ink_errors"], 1024)
        out.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "output_hash"):
            audit_png(self.root, file)

    @unittest.skipUnless(LIVE, "needs local ONNX models and DirectML")
    def test_live(self):
        import numpy as np
        import semantic
        import layout
        from PIL import Image
        from mip.bridge import Panels
        gray = np.full((384, 256), 255, np.uint8)
        gray[20:150, 25:29] = 0
        path = self.root / "page.png"
        Image.fromarray(gray).save(path)
        stage = Panels(path)
        req = stage.request()
        execute(stage, self.ctx, req)
        result = self.db.get("book", "layout", req.entity).value
        self.assertEqual([result["panels"], result["text"]], json.loads(json.dumps(layout.layout(gray))))
        with self.ctx.runtime.stage("materials") as (_, sessions):
            mask = semantic.segment(sessions[0], gray)
            self.assertEqual(mask.shape, gray.shape)
            self.assertEqual(sessions[0].get_providers()[0], "DmlExecutionProvider")
        self.assertFalse(sessions)
        path.write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "Source changed"):
            execute(stage, self.ctx, req)
        self.assertEqual(self.db.get("book", "layout", req.entity).number, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
