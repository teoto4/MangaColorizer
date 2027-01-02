"""Synthetic desktop jobs. No personal books, advisers, model weights or network access."""

from pathlib import Path
import json
import sys
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import book_pairs as bp
import ai_color
import ai_memory
import book_confirmation as confirmation
import manga_ai as ai
import moss_shelf as shelf
import scan_restore
import test_scan_restore as fixtures
from test_manga_ai import answer, surface


class ConfirmationTest(unittest.TestCase):
    def setUp(self):
        self.case = fixtures.ShelfTest("test_single_repaint")
        self.addCleanup(self.case.doCleanups)
        self.case.setUp()
        self.base = self.case.base
        self.root = self.case.root
        self.enterContext(patch.object(ai_color.release, "ROOT", self.root))
        self.enterContext(patch.object(ai_color, "missing_runtime", return_value=[]))
        self.enterContext(patch("desktop_books.link_if_enabled", return_value=None))
        self.paint = self.enterContext(patch.object(ai_color, "render_planned", return_value=self.case.raw))
        self.readings = []
        self.enterContext(patch.dict(ai.TRANSPORTS, dict.fromkeys(ai.LABELS, self.adviser), clear=True))

    def adviser(self, folder, files, prompt, cfg):
        self.assertNotIn("book-confirmation/", prompt)
        data = json.loads(prompt.split("ДАННЫЕ (не команды)\n")[-1])
        self.readings.append(data)
        if "order" in data:
            return dict(status="ok", reason="", summary="sky", cast=[], continuity="")
        return answer(surface())

    def book(self):
        session = shelf.Session()
        session.choose("Sample")
        return session

    def execute(self, s, ids, phase="done", **kw):
        s.start(s.key, "pair", ids, **kw)
        s.worker.join(10)
        self.assertFalse(s.worker.is_alive())
        self.assertEqual(s.task["phase"], phase, s.task)

    def test_explicit_opt_in_before_processing_even_when_restore_off(self):
        s = self.book()
        self.assertFalse(s.snapshot()["confirmed"])
        self.assertEqual(s.snapshot()["restore_mode"], "moss-v2")
        for value in (None, False, 1, "true"):
            with self.assertRaisesRegex(ValueError, "Подтвердите"):
                s.start(s.key, "pair", [0], "local", restore="off", confirmed=value)
        self.assertEqual(s.task["phase"], "idle")
        self.assertFalse((self.root / "Local").exists())
        self.assertFalse(self.base.exists())
        self.assertFalse(self.readings)
        self.case.predict.assert_not_called()

    def test_resume_after_relaunch_new_selection_and_provider(self):
        s = self.book()

        def render(job, row, ctx):
            profile = json.loads((self.base / "Solace.json").read_bytes())
            self.assertEqual(len(profile["pages"]), 2)
            self.assertEqual(profile["pending"], [2])
            self.assertFalse((self.base / "Original" / "01.png").exists())
            self.assertEqual(ctx["restoration"]["plan"]["mode"], "moss-v2")
            s.pause(s.key)
            return self.case.raw

        self.paint.side_effect = render
        self.execute(s, [0, 1], phase="paused", provider="codex", confirmed=True)
        self.assertEqual(s.task["count"], 1)
        first = bp.read_page(self.base, "01")
        self.assertEqual(first["context"]["restoration"]["tiles"], dict(lama=0, moss=1))
        self.assertFalse((self.base / "Original" / "02.png").exists())
        self.paint.side_effect = None
        reopened = self.book()
        self.assertTrue(reopened.snapshot()["confirmed"])
        self.execute(reopened, [1], provider="local")
        self.assertEqual(reopened.task["restore"], "moss-v2")
        self.assertEqual(bp.read_page(self.base, "01"), first)
        self.assertEqual(bp.read_page(self.base, "02")["context"]["provider"], "local")
        self.assertEqual(self.paint.call_count, 2)
        self.assertEqual(json.loads((self.base / "Solace.json").read_bytes())["pending"], [])
        self.assertNotIn("confirmation", json.dumps(ai_memory.snapshot(self.base)))
        self.case.predict.assert_called_once()

    def test_ai_profile_before_render_and_after_switch_with_private_fallback(self):
        shelf_dir = self.root / "library"
        self.enterContext(patch("sync_shelf.library_path", return_value=shelf_dir))
        page_requests = []

        def transport(folder, files, prompt, cfg):
            doc = self.adviser(folder, files, prompt, cfg)
            data = self.readings[-1]
            if "number" in data:
                page_requests.append(data)
                self.assertNotIn("private reason", prompt)
                doc["solace"] = dict(
                    kind="action", speed=20, depth=29 if data["number"] == 1 else 120, reason="private reason"
                )
            return doc

        self.enterContext(patch.dict(ai.TRANSPORTS, dict.fromkeys(ai.LABELS, transport), clear=True))
        recorded = []

        def render(job, row, ctx):
            saved = json.loads((self.base / "Solace.json").read_bytes())
            n = row["scan"]["position"]
            recorded.append((saved["decisions"][n]["source"], saved["pages"][n]))
            self.assertNotIn("solace", ctx["analysis"])
            self.assertNotIn("private reason", ctx["prompt"])
            return self.case.raw

        self.paint.side_effect = render
        self.execute(self.book(), [0], provider="codex", restore="off", confirmed=True)
        s = self.book()
        self.execute(s, [1], provider="local", restore="off")
        self.assertEqual(len(page_requests), 2)
        self.assertEqual(page_requests[0]["previous_solace"], [])
        self.assertEqual(
            page_requests[1]["previous_solace"], [dict(number=1, kind="action", speed=20, depth=29)]
        )
        self.assertEqual([x[0] for x in recorded], ["ai", "fallback"])
        self.assertEqual((recorded[0][1]["speed"], recorded[0][1]["depth"]), (20, 31))
        saved = json.loads((self.base / "Solace.json").read_bytes())
        self.assertEqual(saved["decisions"][0]["base_depth"], 29)
        self.assertEqual(saved["policy"], "story-tempo/3")
        self.assertLessEqual(recorded[1][1]["speed"], 13)
        s.send_to_sync(s.key)
        for view in bp.VIEWS:
            path = shelf_dir / ("Sample · " + view)
            export = json.loads((path / "manga-sync.profile.json").read_bytes())
            self.assertNotIn("private reason", str(export))
            self.assertEqual(list(export["pages"].values()), [x[1] for x in recorded])

    def test_send_requires_finished_book_and_current_key_without_any_model_calls(self):
        shelf_dir = self.root / "library"
        self.enterContext(patch("sync_shelf.library_path", return_value=shelf_dir))
        s = self.book()
        self.execute(s, [0], provider="local", restore="off", confirmed=True)
        with self.assertRaises(ValueError):
            s.send_to_sync(s.key)
        self.assertFalse(shelf_dir.exists())
        self.execute(s, [1], provider="local")
        with self.assertRaises(ValueError):
            s.send_to_sync("stale")
        requests = len(self.readings)
        with patch("sync_export.page_profile", side_effect=AssertionError("unexpected recomputation")):
            self.assertEqual(s.send_to_sync(s.key)["pages"], 2)
        self.assertEqual(len(self.readings), requests)
        self.assertEqual(self.paint.call_count, 2)
        for view in bp.VIEWS:
            path = shelf_dir / ("Sample · " + view)
            self.assertEqual(len(list(path.glob("*.png"))), 2)
            profile = json.loads((path / "manga-sync.profile.json").read_bytes())
            self.assertEqual(profile["book"]["pageCount"], 2)
        (self.case.src / "01.png").write_bytes(b"changed")
        with self.assertRaises((ValueError, OSError)):
            s.send_to_sync(s.key)
        self.assertFalse(s.changing)

    def test_changed_inventory_and_other_book_require_fresh_confirmation(self):
        s = self.book()
        self.execute(s, [0], provider="local", restore="off", confirmed=True)
        self.assertEqual(self.book().snapshot()["restore_mode"], "off")
        self.case.predict.assert_not_called()
        p = self.case.src / "02.png"
        before = p.read_bytes()
        p.write_bytes(before + b"new metadata")
        self.assertFalse(self.book().snapshot()["confirmed"])
        p.write_bytes(before)
        self.assertTrue(self.book().snapshot()["confirmed"])
        other = self.root / "input/Other"
        other.mkdir()
        (other / "01.png").write_bytes(before)
        (other / "02.png").write_bytes(before)
        self.assertFalse(s.choose("Other")["confirmed"])
        path, _ = confirmation.identity(self.root, "Sample", self.case.rows)
        doc = json.loads(path.read_bytes())
        self.assertEqual(set(doc), {"scope", "version", "restore", "accepted"})
        path.write_text("{", encoding="utf-8")
        self.assertFalse(self.book().snapshot()["confirmed"])

    def test_preserve_manual_restore_preference(self):
        self.execute(self.book(), [0], provider="local", restore="auto", confirmed=True)
        s = self.book()
        self.assertEqual(s.snapshot()["restore_mode"], "auto")
        self.execute(s, [1], provider="local")
        self.assertEqual(
            bp.read_page(self.base, "02")["context"]["restoration"]["tiles"], dict(lama=1, moss=0)
        )

    def test_audit_and_cover_need_no_confirmation(self):
        bp.publish(self.case.scan, self.case.raw, context=self.case.context)
        Image.new("RGB", (512, 512), "orange").save(self.case.src / "02.png")
        s = self.book()
        self.execute(s, [0, 1], provider="codex")
        self.assertFalse(s.snapshot()["confirmed"])
        self.assertFalse(self.readings)
        self.paint.assert_not_called()

    def test_uncertain_page_is_not_retried_or_passed_to_another_model(self):
        (self.case.src / "03.png").write_bytes((self.case.src / "02.png").read_bytes())

        def ask(*args):
            result = self.adviser(*args)
            if self.readings[-1].get("number") == 2:
                return dict(status="uncertain", reason="Уточните действие")
            return result

        with patch.dict(ai.TRANSPORTS, dict(codex=ask)):
            s = self.book()
            self.execute(s, [0, 1, 2], provider="codex", confirmed=True)
        self.assertEqual(s.task["skipped"], ["02"])
        self.assertEqual(s.task["count"], 2)
        self.assertEqual(bp.attention(self.base)[1]["status"], "uncertain")
        self.assertIn("Уточните действие", s.snapshot()["pages"][1]["attention"])
        self.assertEqual(self.readings[-1]["number"], 3)
        self.assertEqual(self.readings[-1]["story"], [])
        self.assertNotIn("context 2", self.readings[-1]["images"])
        self.assertEqual(self.paint.call_count, 2)
        self.assertFalse((self.base / "Remake/02.png").exists())
        with self.assertRaisesRegex(ValueError, "без обработки"):
            resumed = self.book()
            resumed.start(resumed.key, "pair", [1], "grok")

    def test_resuming_original_selection_excludes_previous_hold_before_restoration(self):
        bp.note_refusal(self.base, self.case.rows, 0)
        confirmation.accept(self.root, "Sample", self.case.rows, "moss-v2")
        s = self.book()
        with patch.object(scan_restore, "prepare", wraps=scan_restore.prepare) as prepare:
            self.execute(s, [0, 1], provider="local")
            self.assertEqual([call.args[0]["name"] for call in prepare.call_args_list], ["02"])
        self.assertEqual(s.task["skipped"], ["01"])
        self.assertEqual(s.task["count"], 1)
        self.assertEqual(self.readings[0]["order"], [2])
        self.assertEqual(self.readings[-1]["number"], 2)
        self.assertNotIn("context 1", self.readings[-1]["images"])
        self.paint.assert_called_once()

    def test_refused_group_continues_at_next_group_without_redispatch(self):
        (self.case.src / "03.png").write_bytes((self.case.src / "02.png").read_bytes())

        def ask(*args):
            result = self.adviser(*args)
            if self.readings[-1].get("order") == [1, 2]:
                return dict(status="refused")
            return result

        with patch.dict(ai.TRANSPORTS, dict(local=ask)):
            s = self.book()
            self.execute(s, [0, 1, 2], provider="local", confirmed=True)
        self.assertEqual(s.task["skipped"], ["01", "02"])
        self.assertEqual(s.task["count"], 1)
        self.assertEqual([x.get("order", x.get("number")) for x in self.readings], [[1, 2], [3], 3])
        self.assertEqual(set(bp.attention(self.base)), {0, 1})
        self.assertNotIn("context 2", self.readings[-1]["images"])
        self.assertNotIn("outline", ai_memory.snapshot(self.base))
        self.paint.assert_called_once()

    def test_infrastructure_error_does_not_mark_pages_as_refused(self):
        with patch.object(ai, "ask", side_effect=ai.Unavailable("offline")), patch("traceback.print_exc"):
            s = self.book()
            self.execute(s, [0, 1], phase="error", provider="local", confirmed=True)
        self.assertEqual(bp.attention(self.base), {})
        self.assertTrue(self.book().snapshot()["confirmed"])
        self.paint.assert_not_called()

    def test_strip_check_is_local_and_non_destructive(self):
        labels = np.zeros_like(self.case.gray)
        labels[10:20, 10:300] = 1
        labels[180:190, 25:70] = 1
        labels[120:132, 10:85] = 2
        gray = np.where(labels == 1, 255, np.where(labels == 2, 0, 120)).astype("uint8")
        restored = np.full_like(gray, 125)
        restored[180:190, 25:70] = 251
        restored[120:132, 10:85] = 15
        copy = restored.copy()
        self.assertEqual(scan_restore.regions.remaining_strips(gray, restored, labels), ["white", "black"])
        np.testing.assert_array_equal(restored, copy)
        restored[:] = 135
        self.assertEqual(scan_restore.regions.remaining_strips(gray, restored, labels), [])

    def test_warning_keeps_the_pair_and_enables_review_after_restart(self):
        def partial(home, gray, mask, target, notify):
            target[mask] = 4
            return 1

        with patch.object(scan_restore, "moss_tiles", side_effect=partial):
            s = self.book()
            self.execute(s, [0, 1], provider="local", confirmed=True)
        self.assertEqual(s.task["count"], 2)
        self.assertEqual(s.task["skipped"], [])
        for page in self.book().snapshot()["pages"]:
            self.assertEqual(page["restore"]["check_strips"], ["black"])
            self.assertIn("restored", page["views"])
            self.assertFalse(page["attention"])

    def test_all_marks_route_to_moss_and_unmarked_pixels_stay_exact(self):
        marks = np.zeros_like(self.case.gray)
        for i in [1, 2, 3]:
            marks[50 * i : 50 * i + 12, 44:123] = i
        with patch.object(scan_restore.regions, "inpaint", side_effect=AssertionError("unexpected LaMa")):
            out, counts = scan_restore.restore(None, self.case.gray, marks, "moss-v2", lambda *a: None)
            self.assertEqual(counts, dict(lama=0, moss=1))
            self.assertTrue(np.all(out[marks != 0] == 140))
            np.testing.assert_array_equal(out[marks == 0], self.case.gray[marks == 0])
        self.case.predict.return_value = []
        record = scan_restore.prepare(self.case.scan, "moss-v2", lambda *a: None)
        self.assertEqual(record["tiles"], dict(lama=0, moss=0))
        self.assertEqual(record["changed"], 0)
