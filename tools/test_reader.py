# ruff: noqa: E402
"""Synthetic-only contract tests. No OCR, installed weights, user scans or network."""

from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
from mip import reader, reader_assets as assets, reader_evidence as evidence
from mip import reader_process as process, reader_votes as votes

SIZE = [240, 160]
LEFT, RIGHT = [2, 2, 116, 158], [124, 2, 238, 158]
PRIVATE = "СКРЫТО"
BOX = [19, 21, 100, 38]


def panel(source, box, method="rf-detr"):
    packed = json.dumps([source, box], separators=(",", ":")).encode()
    return dict(id="p-" + sha256(packed).hexdigest()[:20], method=method, rect=list(box))


def layout(source):
    return dict(
        version="scene-layout-1",
        source=source,
        panels=[panel(source, box) for box in (LEFT, RIGHT)],
    )


def encode(value):
    return json.dumps(value, ensure_ascii=False).encode()


def proposal(text, box, *, windows=True, paddle=True):
    evidence_ = []
    if windows:
        for name in ("h26.w1.0", "h38.w1.0", "h38.w0.82"):
            evidence_.append(dict(source="windows.lines." + name, text=text))
    for pad in ("0.08", "0.22"):
        evidence_.append(
            dict(
                source="eslav.pad" + pad,
                text=text if paddle else "",
                ctc_mean=0.94 if paddle else 0.0,
                ctc_min=0.9 if paddle else 0.0,
            )
        )
    return dict(method="halo", box=list(box), evidence=evidence_)


def rebuild(raw):
    lines = []
    for order, entry in enumerate(raw["proposals"]):
        entry["id"] = f"l{order:03d}"
        best = votes.choose(entry["evidence"])
        if best:
            lines.append(dict(id=entry["id"], box=list(entry["box"]), **best))
    raw.update(lines=lines, blocks=votes.blocks(lines))
    return raw


def response(source, *items):
    return rebuild(
        dict(
            schema="local-text/v1",
            status="ok",
            source=PRIVATE,
            source_sha256=source,
            sha_scope="file.bytes",
            bounds="pixel.xyxy.half-open",
            width=SIZE[0],
            height=SIZE[1],
            active=["windows", "eslav"],
            warnings=[],
            requested="hybrid",
            eslav=dict(
                model=assets.MODEL,
                provider="CPUExecutionProvider",
                runtime="1.24.4",
                revision=assets.REVISION,
                weights_sha256=assets.WEIGHTS,
                config_sha256=assets.ALPHABET,
            ),
            windows=dict(language="ru", lines=[]),
            proposals=list(items),
            versions=dict(
                python="3.12.10", opencv="5.1.0", numpy="2.5.5", pillow="13.0.0", windows="26100"
            ),
        )
    )


def split_reading(source):
    return response(
        source,
        proposal("ОН", [46, 10, 70, 27]),
        proposal("ПЛА-", [32, 31, 84, 48], paddle=False),
        proposal("ЧЕТ?", [32, 52, 84, 69], windows=False),
    )


class ReaderTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "input").mkdir()
        self.file = self.root / "input" / "Страница-01.png"
        redirect = patch.object(assets, "ROOT", self.root)
        redirect.start()
        self.addCleanup(redirect.stop)
        self.render()

    def render(self, img=None, **options):
        (img or Image.new("L", SIZE, 244)).save(self.file, **options)
        self.sha = sha256(self.file.read_bytes()).hexdigest()
        self.layout = layout(self.sha)
        self.raw = response(self.sha, proposal("ЭТО ВОДА.", BOX))

    def observe(self, record=None, *, source=None, digest=None, geom=None, side_effect=None, **kw):
        raw = self.raw if record is None else record
        payload = raw if isinstance(raw, bytes) else encode(raw)
        with patch.object(process, "run", return_value=payload, side_effect=side_effect) as worker:
            obj = reader.observe(
                self.file if source is None else source,
                self.sha if digest is None else digest,
                self.layout if geom is None else geom,
                **kw,
            )
        self.worker = worker
        self.assertFalse(obj["allow_automatic_action"])
        self.assertTrue(obj["review_required"])
        self.assertEqual(obj["completeness"], "unknown")
        encoded = json.dumps(obj, ensure_ascii=False)
        for field in (
            PRIVATE,
            str(self.root),
            '"text":',
            '"evidence":',
            '"printed_lines":',
            '"source":',
        ):
            self.assertNotIn(field, encoded)
        for signal in obj["signals"]:
            self.assertFalse(signal["allow_automatic_action"])
            self.assertIsNone(signal["visible_probability"])
            self.assertIsNone(signal["region"])
            self.assertIsNone(signal["speaker"])
        return obj

    def rejected(self, outcome, reason=None):
        self.assertNotEqual(outcome["status"], "ok")
        self.assertEqual((outcome["groups"], outcome["signals"]), ([], []))
        self.assertTrue(outcome["reason"])
        if reason is not None:
            self.assertEqual(outcome["reason"], reason)

    def signal(self, sentence=None, **kw):
        data = response(self.sha, proposal(sentence, BOX)) if sentence else None
        obj = self.observe(data, **kw)
        self.assertEqual(obj["status"], "ok", obj["reason"])
        (signal,) = obj["signals"]
        return signal

    def test_literal_is_only_a_panel_check(self):
        a = self.observe(source=self.file.name)
        self.assertEqual((a["status"], a["accepted_lines"]), ("ok", 1))
        self.assertEqual(a["source_sha256"], self.sha)
        self.assertEqual(
            a["geometry_sha256"],
            evidence._fingerprint(evidence.geometry(self.layout, self.sha, SIZE)),
        )
        self.assertEqual(a["ocr_sha256"], sha256(encode(self.raw)).hexdigest())
        self.assertEqual(a["worker_sha256"], process.WORKER_SHA)
        self.assertEqual(a["groups"][0]["panel_rect"], LEFT)
        (s,) = a["signals"]
        self.assertEqual(s["status"], "hypothesis")
        self.assertEqual(s["trigger_support"], ["eslav", "windows"])
        self.assertTrue(s["panel_query"])
        self.assertNotIn("ВОДА", json.dumps(a, ensure_ascii=False))
        self.assertEqual(self.worker.call_args.args[0], self.file.read_bytes())

    def test_empty_is_not_absence(self):
        result = self.observe(response(self.sha))
        self.assertEqual((result["status"], result["reason"]), ("ok", "no_accepted_lines"))
        self.assertEqual(result["signals"], [])

    def test_cancel_before_work(self):
        out = self.observe(stop=lambda: True)
        self.rejected(out, "stop_requested")
        self.assertEqual(out["status"], "cancelled")
        self.worker.assert_not_called()

    def test_cancel_after_disposable_worker(self):
        stopped = False

        def job(*unused):
            nonlocal stopped
            stopped = True
            return encode(self.raw)

        self.rejected(self.observe(stop=lambda: stopped, side_effect=job), "stop_requested")
        self.worker.assert_called_once()

    def test_timeout_and_stop_exception(self):
        for timeout in (0, -5, True, 121, float("nan"), float("inf")):
            self.rejected(self.observe(timeout=timeout), "bad_timeout")
            self.worker.assert_not_called()

        def stopped():
            raise InterruptedError

        self.rejected(self.observe(stop=stopped), "stop_requested")

    def test_sha_mandatory(self):
        for bad in (None, "", ["0"] * 64, "A" * 64, "0" * 64):
            self.rejected(reader.observe(self.file, bad, self.layout))
        self.rejected(self.observe(digest="0" * 64), "source_mismatch")
        self.worker.assert_not_called()

    def test_exif_only_identity(self):
        for orientation in (1, 0, 2, 3, 4, 5, 6, 7, 8):
            exif = Image.Exif()
            exif[274] = orientation
            self.render(exif=exif)
            obj = self.observe()
            if orientation == 1:
                self.assertEqual(obj["status"], "ok")
            else:
                self.rejected(obj, "exif_transform")
                self.worker.assert_not_called()

    def test_alpha_and_palette(self):
        im = Image.new("RGBA", SIZE, (80, 80, 80, 255))
        self.render(im)
        self.assertEqual(self.observe()["status"], "ok")
        for alpha in (0, 254):
            im.putpixel((0, 0), (0, 0, 0, alpha))
            self.render(im)
            self.rejected(self.observe(), "transparent_pixels")
        self.render(Image.new("P", SIZE, 0), transparency=0)
        self.rejected(self.observe(), "transparent_pixels")
        self.render(Image.new("RGB", SIZE, (10, 10, 10)), transparency=(10, 10, 10))
        self.rejected(self.observe(), "transparent_pixels")

    def test_unusable_source(self):
        self.render(
            Image.new("L", SIZE, 0), save_all=True, append_images=[Image.new("L", SIZE, 255)]
        )
        self.rejected(self.observe(), "unsupported_grid")
        self.render(Image.new("1", (2000, 2000)))
        self.rejected(self.observe(), "unsupported_grid")
        self.render(Image.new("1", (8193, 1)))
        self.rejected(self.observe(), "unsupported_grid")
        self.file.write_bytes(b"not an image")
        self.rejected(self.observe(digest=sha256(self.file.read_bytes()).hexdigest()))
        self.worker.assert_not_called()

    def test_no_path_escape_or_redirect(self):
        for path in (
            r"\\server\share\x.png",
            r"\\?\C:\temp\x.png",
            "aa:ads.png",
            "bad./a.png",
            "../outside.png",
            "NUL.png",
            r"C:relative.png",
            r"\rooted.png",
            self.root / "a.png",
        ):
            self.rejected(self.observe(source=path))
            self.worker.assert_not_called()
        target = self.root / "outside.png"
        os.link(self.file, target)
        self.rejected(self.observe(), "not_single_file")
        self.worker.assert_not_called()

    def test_redirected_parent(self):
        old = self.root / "input"
        renamed = self.root / "ordinary"
        old.rename(renamed)
        try:
            old.symlink_to(renamed, target_is_directory=True)
        except OSError:
            if os.name != "nt":
                self.skipTest("Creating local symbolic links is unavailable")
            import _winapi

            _winapi.CreateJunction(str(renamed), str(old))
        self.rejected(self.observe())
        self.worker.assert_not_called()

    def test_changed_source(self):
        def changed(*unused):
            self.file.write_bytes(b"changed")
            return encode(self.raw)

        self.rejected(self.observe(side_effect=changed), "source_changed")

    def test_layout_snapshot(self):
        def changed(*unused):
            self.layout["panels"][0]["rect"][0] = 100
            return encode(self.raw)

        self.assertEqual(self.observe(side_effect=changed)["groups"][0]["panel_rect"], LEFT)

    def test_geometry_identity(self):
        for arg in (
            dict(status="rejected"),
            dict(version="other"),
            dict(source="0" * 64),
            dict(source_hash="0" * 64),
            dict(size=[True, 4]),
            dict(size=[160, 240]),
            dict(panels=self.layout["panels"] * 2),
        ):
            self.rejected(self.observe(geom=dict(self.layout, **arg)))
            self.worker.assert_not_called()
        row = self.layout["panels"][0]
        for arg in (
            dict(status="discarded"),
            dict(id="p-" + "0" * 20),
            dict(method="unknown"),
            dict(rect=[0.0, 0, 80, 90]),
        ):
            self.rejected(self.observe(geom=dict(self.layout, panels=[dict(row, **arg)])))
            self.worker.assert_not_called()

    def test_alternate_grid(self):
        graph = dict(
            version="page-understanding-v1", panels=self.layout["panels"], source_hash=self.sha
        )
        self.rejected(self.observe(geom=graph), "layout_mismatch")
        graph["size"] = SIZE
        self.assertTrue(self.signal(geom=graph)["panel_query"])

    def test_no_fallback_or_arbitrary_panel(self):
        p = self.layout["panels"]
        for panels in (
            [],
            [p[0], panel(self.sha, [4, 5, 80, 98])],
            [panel(self.sha, LEFT, "page-fallback")],
            [panel(self.sha, [0, 0, *SIZE])],
            [panel(self.sha, LEFT, "open-page")],
            [panel(self.sha, [0, 0, 55, 60])],
        ):
            item = self.signal(geom=dict(self.layout, panels=panels))
            self.assertFalse(item["panel_query"] or item["geometry_review"])
            self.assertIsNone(item["panel"])

    def test_line_outside_despite_block_overlap(self):
        # The second line runs over the right edge, even if the union's overlap looks safe.
        a = proposal("ЭТО", [6, 10, 112, 52])
        b = proposal("ВОДА.", [89, 55, 120, 97])
        self.raw = response(self.sha, a, b)
        self.assertEqual(len(self.raw["blocks"]), 1)
        item = self.signal()
        self.assertIsNone(item["panel"])
        self.assertEqual(item["reason"], "line_crosses_panel")

    def test_questions_negation_and_figurative_language(self):
        for phrase in (
            "Это вода?",
            "Это вода",
            "Это не вода.",
            "Мы не знаем, что это кровь.",
            "Это кровь или вода?",
            "Она плачет от смеха.",
            "Если это кровь, позови меня.",
            "Кровь не течёт.",
            "Тогда это была кровь.",
            "Уже ночь?",
            "Это вода. Нет.",
            "Сейчас ночь в Токио.",
            "Вечером будет ночь.",
            "Спокойной ночи!",
            "Он сказал: «Это кровь».",
            "Обычно он плачет.",
            "Не думаю, что это вода.",
            "Вода течёт во сне.",
            "Он плачет, словно ребёнок.",
            "Уже утро, а дождь не идёт.",
        ):
            with self.subTest(phrase=phrase):
                result = self.observe(response(self.sha, proposal(phrase, BOX)))
                self.assertEqual(result["status"], "ok")
                self.assertFalse(
                    any(s["panel_query"] or s["geometry_review"] for s in result["signals"])
                )

    def test_ambiguous_forms_and_substrings(self):
        for phrase in (
            "Я плачу по карте.",
            "Писатель пишет.",
            "Я мочу кисть.",
            "Хватит ныть!",
            "Мочи тряпку.",
            "Водопад.",
            "Это ВОДА-ПАР.",
            "Запишешь?",
            "Кроватка.",
        ):
            with self.subTest(phrase=phrase):
                self.assertFalse(self.observe(response(self.sha, proposal(phrase, BOX)))["signals"])

    def test_question_and_unknown_time_have_no_scene_authority(self):
        self.assertEqual(self.signal("Это кровь?")["speech_act"], "question")
        self.assertEqual(self.signal("Это не вода.")["polarity"], "negative")
        self.assertEqual(self.signal("Ночью.")["reason"], "scope_unspecified")

    def test_direct_questions_offer_only_a_drawing_review(self):
        for phrase in ("Он что, писает?", "Она плачет?", "Ты рыдаешь?", "Течёт вода?"):
            with self.subTest(phrase=phrase):
                hit = self.signal(phrase)
                self.assertEqual(hit["speech_act"], "question")
                self.assertEqual(hit["direct_form"], "action_question")
                self.assertEqual(hit["review_target"], "panel_geometry")
                self.assertEqual(hit["strength"], "weak")
                self.assertFalse(hit["panel_query"] or hit["allow_automatic_action"])
        for phrase in (
            "Друг сказал, он писает?",
            "Он не плачет?",
            "Вчера она плачет?",
            "Она что, плачет от счастья?",
            "Ты плачешь или рыдаешь?",
            "Он писает? Нет.",
        ):
            raw = self.observe(response(self.sha, proposal(phrase, BOX)))
            self.assertEqual(raw["status"], "ok")
            self.assertFalse(any(s["geometry_review"] or s["panel_query"] for s in raw["signals"]))

    def test_single_side_and_retraction(self):
        item = proposal("ОН ПИСАЕТ?", BOX)
        item["evidence"][3]["ctc_min"] = 0.24
        out = self.observe(response(self.sha, item))["signals"][0]
        self.assertIn("weak_ctc_step", out["flags"])
        self.assertIsNone(out["review_target"])
        for x, closed in ((22, True), (140, False)):
            data = response(
                self.sha, proposal("ОН ПЛАЧЕТ?", BOX), proposal("НЕТ!", [x, 98, x + 55, 119])
            )
            report = self.observe(data)
            self.assertEqual(report["status"], "ok")
            self.assertEqual(report["objections"][0]["concepts"], ["*"])
            self.assertIs(bool(report["signals"][0]["geometry_review"]), not closed)

    def test_pure_declared_positive(self):
        for value in (
            "Здесь вода.",
            "Это кровь.",
            "Сейчас ночь.",
            "Она плачет!",
            "Течёт кровь.",
            "Он писает!",
            "Это моча.",
        ):
            out = self.signal(value)
            self.assertTrue(out["panel_query"])
            self.assertEqual(out["strength"], "tentative")
            self.assertFalse(out["geometry_review"] or out["allow_automatic_action"])

    def test_no_single_family_as_consensus(self):
        for windows, paddle in ((False, True), (True, False)):
            self.raw = response(
                self.sha, proposal("ЭТО ВОДА.", BOX, windows=windows, paddle=paddle)
            )
            self.assertFalse(self.signal()["panel_query"])

    def test_conflicting_vote(self):
        entry = proposal("ЭТО ВОДА.", BOX)
        entry["evidence"][-1]["text"] = "ЭТО НЕ ВОДА."
        self.raw = response(self.sha, entry)
        out = self.signal()
        self.assertIn("conflicting_reading", out["flags"])
        self.assertFalse(out["panel_query"])

    def test_joined_prefix_is_not_a_literal_context(self):
        self.raw = response(
            self.sha, proposal("ЭТ-", [37, 31, 78, 48]), proposal("О ВОДА.", [31, 52, 94, 69])
        )
        self.assertEqual(self.raw["blocks"][0]["text"], "ЭТО ВОДА.")
        item = self.signal()
        self.assertFalse(item["panel_query"] or item["geometry_review"])
        self.assertIn("joined_context", item["flags"])

    def test_split_vote_cannot_confirm_word(self):
        self.raw = split_reading(self.sha)
        out = self.signal()
        self.assertEqual(out["trigger_lines"], ["l001", "l002"])
        self.assertEqual(out["trigger_support"], [])
        self.assertEqual(out["reason"], "no_engine_read_whole_word")
        self.assertTrue(out["geometry_review"])
        self.assertEqual(out["review_target"], "original_letters")
        self.assertFalse(out["panel_query"])
        self.assertEqual(out["strength"], "weak")

    def test_trigger_support_and_exact_boxes(self):
        self.raw = split_reading(self.sha)
        s = self.signal()
        self.assertEqual(s["trigger_line_support"], {"l001": ["windows"], "l002": ["eslav"]})
        self.assertEqual(s["trigger_rects"], [[32, 31, 84, 48], [32, 52, 84, 69]])
        self.assertEqual(s["source_sha256"], self.sha)
        self.assertEqual(s["panel_source"], "scene-layout-1")

    def test_hyphenation_stays_a_review_even_when_both_read_fragments(self):
        self.raw = response(
            self.sha,
            proposal("ОН", [46, 10, 70, 27]),
            proposal("ПЛА-", [32, 31, 84, 48]),
            proposal("ЧЕТ.", [32, 52, 84, 69]),
        )
        self.assertFalse(self.signal()["panel_query"])
        self.assertEqual(self.signal()["review_target"], "original_letters")
        self.raw["splice"] = dict(
            version="splice-ru/1",
            status="ok",
            rows=[dict(ids=["l001", "l002"], windows=True, eslav=True, verdict="corroborated")],
        )
        item = self.signal()
        self.assertFalse(item["panel_query"])
        self.assertEqual(item["review_target"], "panel_geometry")

    def test_one_uncertain_recognizer_step(self):
        self.raw["proposals"][0]["evidence"][-1]["ctc_min"] = 0.02
        item = self.signal()
        self.assertEqual(item["reason"], "weak_ctc_step")
        self.assertFalse(item["panel_query"])

    def test_only_unique_panels_can_recheck_letters(self):
        self.raw = split_reading(self.sha)
        self.assertFalse(self.signal(geom=dict(self.layout, panels=[]))["geometry_review"])
        self.raw["proposals"][1]["evidence"][-1]["text"] = "НЕ ПЛА-"
        rebuild(self.raw)
        out = self.signal()
        self.assertFalse(out["geometry_review"] or out["panel_query"])

    def test_native_disagreement_below_assignment_threshold(self):
        # The full-page native words all fit the proposed crop. Its tighter line
        # straddles the native-vote threshold (IoU = 0.46), with no orphan box.
        box = [27, 24, 90, 34]
        for text in ("ЭТО НЕ ВОДА.", "ЭТО ВОДА?", "ЭТО КРОВЬ.", "ЭТО ВОДА."):
            with self.subTest(text=text):
                parts = text.split(" ")
                step = (box[2] - box[0]) // len(parts)
                words = [
                    dict(
                        box=[
                            27 + n * step,
                            24,
                            27 + (n + 1) * step - 1 if n + 1 < len(parts) else 90,
                            34,
                        ],
                        text=part,
                    )
                    for n, part in enumerate(parts)
                ]
                self.raw["windows"]["lines"] = [dict(box=box, words=words, text=text)]
                obj = self.observe()
                self.assertEqual(obj["unmatched_windows_words"], [])
                (note,) = obj["signals"]
                self.assertEqual(note["panel_query"], text == "ЭТО ВОДА.")
                if text != "ЭТО ВОДА.":
                    self.assertIn("conflicting_native_context", note["flags"])

    def test_unassigned_native_negation_stops_splice(self):
        self.raw = split_reading(self.sha)
        box = [48, 15, 68, 22]
        self.raw["windows"]["lines"] = [dict(box=box, words=[dict(box=box, text="НЕ")], text="НЕ")]
        item = self.signal()
        self.assertFalse(item["geometry_review"] or item["panel_query"])
        self.assertIn("conflicting_native_context", item["flags"])

    def test_unmatched_native_word_even_if_one_pixel_touches(self):
        box = [99, 22, 111, 34]
        self.raw["windows"]["lines"] = [
            dict(box=box, words=[dict(box=box, text=PRIVATE)], text=PRIVATE)
        ]
        out = self.observe()
        self.assertEqual(out["unmatched_windows_words"], [box])
        self.assertFalse(out["signals"][0]["panel_query"])

    def test_diagonal_unread_prefix_is_not_safe(self):
        self.raw = response(
            self.sha,
            proposal("ЭТО ВОДА.", BOX),
            proposal("", [6, 8, 18, 20], windows=False, paddle=False),
        )
        self.assertEqual(self.signal()["reason"], "nearby_fragment")
        self.assertFalse(self.signal()["panel_query"])

    def test_jpeg_and_non_identity_orientation(self):
        self.file = self.file.with_suffix(".jpg")
        self.render(Image.new("RGB", SIZE, (250, 250, 250)))
        self.assertEqual(self.observe()["status"], "ok")
        exif = Image.Exif()
        exif[274] = 2
        self.render(Image.new("RGB", SIZE, (250, 250, 250)), exif=exif)
        self.rejected(self.observe(), "exif_transform")

    def test_unread_fragment(self):
        self.raw = response(
            self.sha,
            proposal("ЭТО ВОДА.", BOX),
            proposal("", [20, 40, 90, 54], windows=False, paddle=False),
        )
        out = self.observe()
        self.assertEqual(len(out["unread_proposals"]), 1)
        self.assertEqual(out["signals"][0]["reason"], "nearby_fragment")
        self.assertFalse(out["signals"][0]["panel_query"])

    def test_retraction_and_panel_isolation(self):
        for answer in ("НЕТ.", "ЭТО НЕ ВОДА."):
            self.raw = response(
                self.sha, proposal("ЭТО ВОДА.", BOX), proposal(answer, [15, 99, 95, 116])
            )
            self.assertFalse(self.observe()["signals"][0]["panel_query"])
            self.raw = response(
                self.sha, proposal("ЭТО ВОДА.", BOX), proposal(answer, [130, 99, 211, 116])
            )
            self.assertTrue(self.observe()["signals"][0]["panel_query"])

    def test_native_only_retraction_stays_in_its_panel(self):
        for text, veto in (("НЕТ!", True), ("ЭТО НЕ ВОДА.", True), ("ЭТО НЕ КРОВЬ.", False)):
            for left in (True, False):
                box = [15, 103, 95, 116] if left else [130, 103, 211, 116]
                self.raw["windows"]["lines"] = [
                    dict(box=box, words=[dict(box=box, text=text)], text=text)
                ]
                note = self.signal()
                self.assertEqual(note["panel_query"], not (left and veto), (text, left))
                if left and veto:
                    self.assertIn("possible_retraction", note["flags"])

    def test_unavailable_means_no_observation(self):
        for state in ("degraded", "unavailable", "deferred", "invalid"):
            self.rejected(self.observe(dict(self.raw, status=state, reason=PRIVATE)))
        reply = dict(schema="local-text/v1", status="unavailable", reason="language_unavailable")
        self.rejected(self.observe(reply), "language_unavailable")
        self.rejected(
            self.observe(dict(self.raw, windows=dict(language="en", lines=[]))), "wrong_language"
        )
        self.rejected(self.observe(dict(self.raw, active=["windows"])), "incomplete_ocr")
        self.rejected(self.observe(dict(self.raw, warnings=[PRIVATE])), "incomplete_ocr")

    def test_model_and_source_fingerprints(self):
        for update in (
            dict(model=PRIVATE),
            dict(revision="9" * 40),
            dict(provider="DmlExecutionProvider"),
            dict(weights_sha256="0" * 64),
            dict(config_sha256="1" * 64),
        ):
            raw = dict(self.raw, eslav=dict(self.raw["eslav"], **update))
            self.rejected(self.observe(raw), "wrong_recognizer")
        for update in (
            dict(width=99),
            dict(source_sha256="1" * 64),
            dict(sha_scope="synthetic.gray8"),
            dict(width=float(SIZE[0])),
            dict(bounds="normalized"),
        ):
            self.rejected(self.observe(dict(self.raw, **update)), "ocr_source_mismatch")
        self.rejected(
            self.observe(dict(self.raw, versions=dict(self.raw["versions"], python=PRIVATE)))
        )

    def test_host_rebuilds_votes_and_blocks(self):
        for kind in ("lines", "proposals", "blocks"):
            raw = deepcopy(self.raw)
            raw[kind][0]["box"][0] += 1
            self.rejected(self.observe(raw))
            raw = deepcopy(self.raw)
            raw[kind] *= 2
            self.rejected(self.observe(raw))
        raw = deepcopy(self.raw)
        raw["lines"][0]["text"] = "ЭТО КРОВЬ."
        raw["blocks"][0].update(text="ЭТО КРОВЬ.", printed_lines=["ЭТО КРОВЬ."])
        self.rejected(self.observe(raw), "unverified_line")
        self.raw["blocks"][0]["text"] = "ЭТО КРОВЬ."
        self.rejected(self.observe(), "invalid_groups")

    def test_unknown_evidence_and_native_forgery(self):
        data = deepcopy(self.raw)
        data["proposals"][0]["evidence"][0]["source"] = "windows.lines.fake"
        self.rejected(self.observe(data), "invalid_vote")
        data = deepcopy(self.raw)
        data["proposals"][0]["evidence"][0].update(source="windows.page", iou=1.0)
        self.rejected(self.observe(data), "invalid_native_vote")
        data = deepcopy(self.raw)
        data["proposals"][0]["evidence"][-1]["ctc_mean"] = 1.01
        self.rejected(self.observe(data), "invalid_ctc")
        data = deepcopy(self.raw)
        data["proposals"][0]["evidence"].append(data["proposals"][0]["evidence"][0])
        self.rejected(self.observe(data), "invalid_vote")

    def test_malformed_json(self):
        self.rejected(self.observe(b'{"x":0,"x":1}'), "duplicate_field")
        self.rejected(self.observe(b'{"x":NaN}'), "invalid_number")
        self.rejected(self.observe(b"x" * (process.MAX_REPLY + 1)), "bad_response_size")
        self.rejected(self.observe(b"{}"))
        self.rejected(self.observe(b"\xff"))

    def test_splice_does_not_promote_a_question(self):
        self.raw = split_reading(self.sha)
        self.assertFalse(self.observe()["splice"]["rows"])
        row = dict(ids=["l001", "l002"], windows=True, eslav=True, verdict="corroborated")
        self.raw["splice"] = dict(version="splice-ru/1", status="ok", rows=[row])
        with patch.object(evidence, "PINNED", ()):
            self.rejected(self.observe(), "unverified_splice")
        with patch.object(evidence, "PINNED", (("reader_splice", "0" * 64),)):
            out = self.signal()
            self.assertEqual(out["splice_verdict"], "corroborated")
            self.assertEqual(out["reason"], "question")
            self.assertTrue(out["geometry_review"])
            self.assertEqual(out["review_target"], "panel_geometry")
            self.assertEqual(out["primary_reason"], "no_engine_read_whole_word")
            self.assertEqual((out["speech_act"], out["strength"]), ("question", "weak"))
            self.assertFalse(out["panel_query"] or out["allow_automatic_action"])
            self.assertEqual(out["trigger_support"], [])
            row.update(verdict="conflict", windows=False)
            self.assertEqual(self.signal()["reason"], "splice_conflict")
            self.raw["splice"]["rows"] = []
            self.assertTrue(self.signal()["geometry_review"])

    def test_splice_must_cover_exactly_one_complete_chain(self):
        self.raw = split_reading(self.sha)
        row = dict(ids=["l001", "l002"], windows=True, eslav=True, verdict="corroborated")
        with patch.object(evidence, "PINNED", (("reader_splice", "0" * 64),)):
            for items in (
                [dict(row, ids=["l001"])],
                [dict(row, ids=["l000", "l001"])],
                [row, row],
                [dict(row, windows=False)],
                [dict(row, verdict="ok")],
                [dict(row, text=PRIVATE)],
            ):
                self.raw["splice"] = dict(version="splice-ru/1", status="ok", rows=items)
                self.rejected(self.observe())


if __name__ == "__main__":
    unittest.main(verbosity=2)
