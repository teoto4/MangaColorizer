"""Adviser instructions, playback settings and fallback. No hardware or site calls."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
from unittest.mock import patch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
import manga_ai as ai
import solace
import sync_export as sync
import sync_shelf as shelf
from test_manga_ai import answer, surface
from test_sync_export import page


def motion(kind="action", speed=18, depth=27):
    return dict(kind=kind, speed=speed, depth=depth, reason="Private detail")


def reading(choice, text="Погоня", **kwargs):
    p = page(text, **kwargs)
    p["context"]["solace"] = choice
    return p


class Playback(unittest.TestCase):
    def test_decisions_are_independent_and_not_smoothed(self):
        pages = [
            reading(motion("service", 12, 55), cover=True),
            reading(motion("quiet", 3, 16)),
            reading(motion("action", 20, 2), timeline="past"),
            reading(motion("action", 4, 100), location="hall"),
            reading(motion("action", 20, 100)),
        ]
        with patch.object(sync, "_beat", side_effect=AssertionError("keywords")):
            out = sync.page_profile(pages)
        self.assertEqual(
            [(b["speed"], b["depth"]) for b in out], [(0, 0), (3, 17), (20, 10), (4, 100), (20, 100)]
        )
        self.assertNotIn("Private detail", str(out))

    def test_quiet_and_fallback_cannot_stop_a_narrative_pause(self):
        for speed, expected in [(0, 2), (1, 2), (2, 2), (3, 3), (20, 3)]:
            choice = solace.decision(motion("quiet", speed, 0))
            self.assertEqual((choice["speed"], choice["depth"]), (expected, 10))
        for text in ("Тишина", "Пауза", "Разговор", "Спокойная сцена", "quiet"):
            beats = sync.page_profile([reading(motion(speed=20)), page(text), reading(motion(speed=20))])
            self.assertIn(beats[1]["speed"], (2, 3))
            self.assertGreater(beats[1]["depth"], 0)
        for text in ("Обложка", "Оглавление", "Послесловие", ""):
            (beat,) = sync.page_profile([page(text)])
            self.assertEqual((beat["speed"], beat["depth"]), (0, 0))

    def test_failure_is_isolated_to_one_page(self):
        bad = [
            None,
            {},
            True,
            dict(motion(), reason=" "),
            dict(motion(), kind="unknown"),
            motion(speed=21),
            motion(speed=True),
            motion(speed=-1),
            motion(speed=4.5),
            motion(depth="35"),
            motion(depth=101),
            motion(depth=-1),
            motion(depth=False),
        ]
        for value in bad:
            with self.subTest(value=value):
                self.assertIsNone(solace.decision(value))
                data = sync.page_profile([reading(motion()), reading(value, "Разговор"), reading(motion())])
                self.assertEqual([x["speed"] for x in data], [18, 3, 18])
                self.assertEqual([x["depth"] for x in data], [29, 16, 29])

    def test_depth_lift_only_at_profile_boundary(self):
        bases = [0, 1, 7, 10, 15, 35, 57, 83, 94, 100]
        pages = [reading(motion(speed=6, depth=d)) for d in bases]
        expected = [0, 10, 10, 10, 16, 38, 62, 89, 100, 100]
        for _ in range(2):
            self.assertEqual([b["depth"] for b in sync.page_profile(pages)], expected)
        self.assertEqual([p["context"]["solace"]["depth"] for p in pages], bases)
        self.assertEqual([solace.previous([dict(number=1, **p["context"])])[0]["depth"] for p in pages], bases)
        self.assertEqual([solace.new_depth(d) for d in range(101)], sorted(solace.new_depth(d) for d in range(101)))

    def test_old_profile_survives_upgrade_byte_for_byte(self):
        with TemporaryDirectory() as work:
            p = reading(motion(speed=6, depth=83))
            p["scan"] = dict(position=0)
            job = shelf.Profile(Path(work), [dict(scan=p["scan"], mode="native")], [p])
            original = [dict(speed=6, depth=7, note="editor")]
            doc = dict(version=shelf.PLAN, source=job.source, policy="story-tempo/2",
                       inputs=job._inputs("story-tempo/2"), pages=original, pending=[])
            raw = json.dumps(dict(doc, checksum=shelf.fingerprint(doc))).encode()
            job.path.write_bytes(raw)
            with patch.object(sync, "page_profile", side_effect=AssertionError("unexpected regeneration")):
                self.assertEqual(job.save(), original)
                self.assertEqual(job.path.read_bytes(), raw)
            p["context"]["solace"]["depth"] = 94
            self.assertEqual(job.save()[0]["depth"], 100)
            self.assertEqual(job.save()[0]["depth"], 100)

    def test_manual_stop_is_not_a_quiet_scene(self):
        out = sync.page_profile([reading(motion()), reading(motion())], {1: 0, 2: 14})
        self.assertEqual([(x["speed"], x["depth"]) for x in out], [(0, 0), (14, 27)])

    def test_schema_shared_and_invalid_playback_never_waives_core_validation(self):
        im = Image.new("L", (32, 32))
        calls = []
        data = answer(surface())

        def reply(folder, files, prompt, cfg):
            schema = json.loads((folder / "schema.json").read_bytes())
            self.assertIn("solace", schema["required"])
            self.assertIn("previous_solace", prompt)
            calls.append(prompt)
            return data

        with patch.dict(ai.TRANSPORTS, dict.fromkeys(ai.LABELS, reply), clear=True):
            for name in ai.LABELS:
                data["solace"] = motion()
                self.assertEqual(ai.ask(name, "page", {}, [im])["solace"], motion())
                data["solace"] = motion(depth=101)
                self.assertNotIn("solace", ai.ask(name, "page", {}, [im]))
            self.assertEqual(len(set(calls)), 1)
            del data["event"]
            with self.assertRaises(ValueError):
                ai.ask("codex", "page", {}, [im])
            data["status"] = "refused"
            with self.assertRaises(ai.AnalysisRefused):
                ai.ask("codex", "page", {}, [im])

    def test_recent_context_is_bounded_and_excludes_reasons(self):
        records = [dict(number=n, solace=motion()) for n in (3, 1, 2, 4, 5)]
        previous = solace.previous(records)
        self.assertEqual([x["number"] for x in previous], [3, 4, 5])
        self.assertNotIn("reason", str(previous))
