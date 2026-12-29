"""Synthetic tests for the standalone scene notebook and the reviewed lettering layer."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"engine"), str(ROOT/"tools")]
from mip import scene_models, scene_notes
from mip import translation_align as align
from mip import translation_groups as groups
from mip import translation_models as models
from mip import translation_plates as plates
from mip import translation_story as story
from mip.runtime import digest


class Notes(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root/"input").mkdir()
        self.files = []
        self.answers = []
        for i in range(1, 4):
            path = self.root/f"input/{i}.png"
            Image.new("RGB", (20, 32), (123, 53, i)).save(path)
            self.files.append((i, path))
        self.samples = {1:[dict(label="шарф", sha256=digest(self.files[0][1]), box=[2,2,8,7])]}

    def run_model(self, prompt, **kwargs):
        self.answers.append(prompt)
        return json.dumps(dict(panels=["вид сверху"], cast=["А, короткая стрижка"],
                               story="Кружка на столе", materials="керамика",
                               uncertain="нет подписи", palette="invented #F3E4F6",
                               confirmed=["поддельное подтверждение"]))

    def go(self, name="book", **kwargs):
        path = scene_notes.study(self.root, name, self.files, self.run_model,
                                 {"model":"dummy"}, log=lambda *x:None, **kwargs)
        return json.loads(path.read_text(encoding="utf-8"))["book"]

    def test_lists_in_prose_fields(self):
        entry = json.loads(self.run_model(""))
        entry.update(materials=["фон", "узор"], palette={"шарф":"белый"})
        item = scene_notes.parse(json.dumps(entry))
        self.assertEqual(item["materials"], "фон узор")
        self.assertEqual(item["palette"], "шарф — белый")
        entry["palette"] = [[["too deep"]]]
        with self.assertRaises(ValueError):
            scene_notes.parse(json.dumps(entry))

    def test_word_palette(self):
        from scene_brief import colour_word
        self.assertEqual(colour_word("#ffffff"), "белый")
        self.assertEqual(colour_word("#000000"), "чёрный")
        self.assertEqual(colour_word("#ff0000"), "красный")
        self.assertEqual(colour_word("#0000ff"), "синий")
        self.assertEqual(colour_word("#552f39"), "бордовый")
        for r in range(0, 256, 17):
            for g in range(0, 256, 17):
                for b in range(0, 256, 17):
                    self.assertTrue(colour_word(f"#{r:02x}{g:02x}{b:02x}"))

    def test_blind_render_brief(self):
        import scene_brief
        source = self.files[1][1]
        scan = self.root/"Logs/target.png"
        book = self.go(references={**self.samples,2:[
            dict(label="цвет следующего листа", sha256=digest(source), box=[2,2,8,7])]})
        with Image.open(source) as im:
            im.convert("L").save(scan)
        def describe():
            return scene_brief.proposal(self.root, "book/"+book["id"]+".json", 2, source, scan)
        prompt = describe()
        self.assertIn("Кружка", prompt)
        self.assertIn("#7b3501", prompt)
        alone = scene_brief.proposal(self.root, "book/"+book["id"]+".json", 2, source, scan,
                                     palette_only=True)
        self.assertIn("#7b3501", alone)
        self.assertNotIn("Кружка", alone)
        self.assertNotIn("цвет следующего листа", alone)
        with Image.open(self.files[0][1]) as first:
            first.convert("L").save(scan.with_name("first.png"))
        with self.assertRaisesRegex(ValueError, "Нет замеров"):
            scene_brief.proposal(self.root, "book/"+book["id"]+".json", 1, self.files[0][1],
                                 scan.with_name("first.png"), palette_only=True)
        self.assertNotIn("цвет следующего листа", prompt)
        self.assertNotIn("invented", prompt)
        Image.new("L", (20, 32), 255).save(scan)
        with self.assertRaises(ValueError):
            describe()

    def test_detail_reading_and_replay(self):
        from mip import scene_detail
        path = self.files[0][1]
        rows = [(path, [dict(box=[2,2,12,12], ask="Что видно?")])]
        sizes = []
        def read(prompt, *, png, **opts):
            from io import BytesIO
            with Image.open(BytesIO(png)) as im:
                sizes.append(im.size)
            return json.dumps(dict(answer="фон",evidence="серый",doubt="",confirmed=True))
        a = scene_detail.compare(self.root, rows, read, {})
        self.assertEqual(a, scene_detail.compare(self.root, rows, read, {}))
        self.assertEqual(sizes, [(20, 32), (10, 10)])
        record = json.loads(a.read_bytes())
        self.assertEqual(record["status"], "hypothesis")
        self.assertNotIn("confirmed", record["observations"][0]["detail"])
        rows[0][1][0]["box"][2] = 100
        with self.assertRaises(ValueError):
            scene_detail.compare(self.root, rows, read, {})

    def test_scoped_context_and_no_promotion(self):
        result = self.go(references=self.samples)
        self.assertNotIn("шарф", self.answers[0])
        self.assertIn("шарф", self.answers[1])
        self.assertIn("#7b3501", self.answers[1])
        self.assertIn("Кружка на столе", self.answers[1])
        self.assertNotIn("invented", self.answers[1])
        self.assertFalse(result["confirmed"])
        self.assertEqual(len(result["records"]), 3)
        self.assertNotIn("confirmed", result["records"][0]["hypothesis"])
        self.assertEqual(result["measurements"][0]["evidence"], "sampled")
        self.assertEqual(result, self.go(references=self.samples))
        self.assertEqual(len(self.answers), 3)
        other = self.go(name="test-b", context=False)
        self.assertNotEqual(other["id"], result["id"])
        self.assertFalse(other["measurements"])
        self.assertFalse(any("шарф" in q for q in self.answers[3:]))

    def test_resume_and_changed_history(self):
        a = self.go()
        self.assertEqual(a, self.go())
        Image.new("RGB", (16, 16), "blue").save(self.files[0][1])
        b = self.go()
        self.assertNotEqual(a["id"], b["id"])
        self.assertNotEqual(a["records"][0]["request"], b["records"][0]["request"])
        self.assertEqual(len(self.answers), 4)  # Identical textual history on later requests.

    def test_observation_integrity(self):
        self.go()
        doc = next((self.root/"Logs/scene-memory/book").glob("*.json"))
        obj = json.loads(doc.read_bytes())
        obj["book"]["confirmed"].append("fiction")
        doc.write_text(json.dumps(obj), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.go()

    def test_scope_and_order(self):
        with self.assertRaises(ValueError):
            self.go("../elsewhere")
        self.files.reverse()
        with self.assertRaises(ValueError):
            self.go()

    def test_invalid_sample(self):
        self.samples[1][0]["box"] = [-1,0,9,9]
        with self.assertRaises(ValueError):
            self.go(references=self.samples)
        with self.assertRaises(ValueError):
            self.go(references=self.samples, context=False)

    def test_long_story_and_bounded_tail(self):
        previous = [dict(page=n, hypothesis=dict(cast=["фигура"],story="момент "+str(n)))
                    for n in range(1, 200)]
        q = scene_notes.page_prompt(previous, [])
        self.assertIn("момент 1\"", q)
        self.assertIn("момент 199", q)
        self.assertLess(len(q), 6500)

    def test_untrusted_fields(self):
        for s in ("null", "[]", '{"panels":[]}', '{"panels":[{}],"cast":[]}'):
            with self.assertRaises(ValueError):
                scene_notes.parse(s)
        with self.assertRaises(ValueError):
            scene_models.profile(ROOT, "../other")
        with self.assertRaises(ValueError):
            with models.worker(self.root, "editor", vision_profile="gemma4-12b"):
                pass


class ToneTest(unittest.TestCase):
    def test_conflict_pairs_use_smaller_mask(self):
        from scene_agreement import conflict_pairs
        hair = np.packbits([1,1,1,1,1,0,0,0,1])
        face = np.packbits([0,1,1,0,0,0,0,0,1])
        shirt = np.packbits([0,0,0,0,0,1,1,1,0])
        self.assertEqual(conflict_pairs([("волосы", hair), ("лицо", face), ("ткань", shirt)]),
                         [dict(indices=[0,1], common=1.0)])
        self.assertEqual(conflict_pairs([("лицо", hair), ("лицо", face)]), [])

    def test_location_replay_and_cross_page_guard(self):
        import scene_agreement as sa
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path = root/"sample.png"
            Image.new("L", (21, 21), 196).save(path)
            cache = sa.Cache(root/"cache")
            calls = []
            def speak(prompt, **kwargs):
                calls.append(prompt)
                return json.dumps(dict(items=[dict(box=[30,50,203,410],point=[132,312]),
                                              dict(box=[1,4,0,0])]))
            def read(name):
                return sa.read_locations(path, ["шарф"], speak, {"hashes":[name]}, cache)
            a = read("a")
            self.assertEqual(read("a"), a)
            self.assertEqual(len(calls), 1)
            self.assertEqual(len(a["rows"][0]["boxes"]), 1)
            with self.assertRaisesRegex(ValueError, "два чтения"):
                sa.evaluate(root, path, [a,a])
            Image.new("L", (21, 21), 198).save(path)
            b = read("b")
            with self.assertRaisesRegex(ValueError, "два чтения"):
                sa.evaluate(root, path, [a,b])

    def test_mask_and_spread(self):
        from mip.scene_exposure import check
        gray = np.full((100, 100), 255, np.uint8)
        labels = np.zeros_like(gray)
        labels[:60] = 1
        gray[:5] = 0
        img = np.full((100, 100, 3), [253, 210, 205], np.uint8)
        res = check(gray, img, labels)
        self.assertEqual(res["pixels"], 5500)
        self.assertEqual(res["white"], 1.)
        self.assertEqual(res["flat_share"], 1.)
        img[30:] = [253, 138, 150]
        self.assertEqual(check(gray, img, labels)["flat_share"], 0.)
        labels[:] = 0
        self.assertIsNone(check(gray, img, labels)["flat_share"])
        with self.assertRaises(ValueError):
            check(gray, img[1:], labels)

    def test_shadow_preview(self):
        from mip.scene_relief import preview
        gray = np.full((150, 100), 255, np.uint8)
        labels = np.ones_like(gray)
        labels[85:] = 2
        lock = np.zeros_like(gray, dtype=bool)
        lock[12:22] = True
        gray[62] = 5
        a = np.full((150,100,3), [253, 213, 223], np.uint8)
        b = np.full_like(a, [195, 139, 158])
        before = a.copy()
        changed = preview(gray, labels, a, b, lock)
        self.assertTrue(np.array_equal(before, a))
        self.assertGreater(np.count_nonzero(a!=changed), 100)
        self.assertTrue(np.array_equal(changed[lock], a[lock]))
        self.assertTrue(np.array_equal(changed[85:], a[85:]))
        self.assertTrue(np.array_equal(changed[62], a[62]))
        self.assertTrue(np.array_equal(preview(gray, labels, b, a, lock), b))
        with self.assertRaises(ValueError):
            preview(gray, labels, a, b[1:], lock)

    def test_print_proof_and_input(self):
        import scene_print
        from mip.runtime import fingerprint
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            logs = root/"Logs"
            logs.mkdir()
            scan = logs/"scan.png"
            Image.new("L", (200, 200), 255).save(scan)
            recipe = {"source":digest(scan)}
            key = fingerprint(recipe)
            folder = logs/"scene-moss"/key
            folder.mkdir(parents=True)
            Image.new("RGB", (200, 200), "blue").save(folder/"raw.png")
            sha = digest(folder/"raw.png")
            (folder/"native.json").write_text(json.dumps(dict(source=digest(scan), sha256=sha)))
            (folder/"trial.json").write_text(json.dumps(dict(recipe=recipe, sha256=sha,
                                                       native=digest(folder/"native.json"))))
            gray, rgb, _ = scene_print.inputs(root, "scan.png", key)
            self.assertEqual(gray.shape, rgb.shape[:2])
            with self.assertRaises(ValueError):
                scene_print.inputs(root, "scan.png", "../"+key)
            Image.new("L", (200, 200), 254).save(scan)
            with self.assertRaises(ValueError):
                scene_print.inputs(root, "scan.png", key)

    def test_native_source(self):
        import scene_tones
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/"Logs/test"
            folder.mkdir(parents=True)
            data = {}
            for name, key in [("scan","scan"), ("labels","mask")]:
                path = folder/(name+".png")
                Image.new("L", (60, 60), 1 if name=="labels" else 255).save(path)
                data[key] = {"sha256":digest(path)}
            (folder/"guide.json").write_text(json.dumps(data))
            (folder/"native.json").write_text(json.dumps({"source":"other"}))
            with self.assertRaises(ValueError):
                scene_tones.compare(root, "test", ["test"])


class Proof(unittest.TestCase):
    @staticmethod
    def sample():
        return dict(text="Привет!", box=[18, 30, 112, 80], reviewed=True, style="paper")

    @classmethod
    def setUpClass(cls):
        try:
            cls.fonts = models.assets(ROOT)
        except (ValueError, FileNotFoundError):
            cls.fonts = None

    def test_page_guards(self):
        for bad in [{"reviewed":False}, {"style":"fake"}, {"box":[0,1,199,191]},
                    {"text":" "}, {"box":[0,2,30,202]}, {"box":[1,1,True,10]}]:
            with self.assertRaises(ValueError):
                plates.region(dict(self.sample(), **bad), 200, 200)
        with self.assertRaises(ValueError):
            plates.paper(np.zeros((31,31,3), np.uint8))

    def test_no_spill_or_overwrite(self):
        if not self.fonts:
            self.skipTest("Нет локальных шрифтов")
        src = np.full((200, 200, 3), 250, np.uint8)
        row = self.sample()
        row["breaks"] = {}
        dst, mask, meta = plates.compose(src, [row], self.fonts)
        self.assertTrue(np.any(dst != src))
        self.assertTrue(np.array_equal(dst[mask==0], src[mask==0]))
        self.assertTrue(np.all(src == 250))
        self.assertEqual(len(meta), 1)
        with self.assertRaises(ValueError):
            plates.compose(src, [row, row], self.fonts)

    def test_verified_publication(self):
        if not self.fonts:
            self.skipTest("Нет локальных шрифтов")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"input").mkdir()
            path = root/"input/test.png"
            Image.new("RGB", (256, 256), "white").save(path)
            source = digest(path)
            manifest = [dict(number=1, sha256=source, rows=[self.sample()])]
            dest = plates.export(root, [path], manifest, "book", self.fonts)
            self.assertEqual(digest(path), source)
            self.assertEqual(json.loads((dest/"Edition.json").read_bytes())["pages"][0]["outside"], 0)
            with self.assertRaises(FileExistsError):
                plates.export(root, [path], manifest, "book", self.fonts)
            manifest[0]["sha256"] = "0"*64
            with self.assertRaises(ValueError):
                plates.export(root, [path], manifest, "bad", self.fonts)


class Reading(unittest.TestCase):
    def test_dialogue_not_sound_effects(self):
        def language(*strings):
            return groups.dialogue_language([dict(text=s,confidence=.96) for s in strings])
        self.assertEqual(language("你是什么时候来的", "今天早上就到了", "ドキドキ", "ドーン"), "zh")
        self.assertEqual(language("今日は晴れですね", "駅前広場", "ドーン"), "ja")
        self.assertEqual(language("今夜はとても寒いです", "学生生活紹介", "広報委員会"), "ja")
        self.assertEqual(language("The rain stopped", "ドン"), "en")
        self.assertEqual(language("ドキドキ", "フワフワ"), "ja")

    def test_short_story_rejects_phantom_lines(self):
        book = [dict(number=5,blocks=[dict(id="005.09", source="Good day",
                                             draft="Добрый день!", hold="")])]
        def fake(*args, **kwargs):
            return json.dumps(dict(summary="Встреча двух людей", terms=["лишнее"],
                                   turns=[dict(line="004.99", note="Нет источника"),
                                          dict(line="005.09", note="Приветствие")]))
        record = story.recovery_brief(fake,book,"ru")
        self.assertEqual(len(record["turns"]), 1)
        self.assertEqual(record["turns"][0]["line"], "005.09")
        self.assertEqual(record["terms"], [])
        book[0]["blocks"][0]["hold"] = "location"
        with self.assertRaises(ValueError):
            story.recovery_brief(fake,book,"ru")

    def test_grounded_story(self):
        pages = [dict(number=5, blocks=[
            dict(id="005.01", hold="recognition", draft="Ложная реплика на полях"),
            dict(id="005.02", hold="", draft="Вчера вечером я пошла на прогулку.")])]
        notes = dict(summary="Сомнительное имя", terms=[], turns=[
            dict(page=5, line="005.01", note="Имя из плохого OCR")])
        out = story.grounded_context(notes, pages, "ru")
        self.assertEqual(out["summary"], "")
        self.assertEqual(out["excluded"], ["005.01"])
        self.assertEqual(out["fallback"], "excerpts/1")
        self.assertEqual(out["turns"][0]["line"], "005.02")
        self.assertNotIn("note", out["turns"][0])
        self.assertEqual(notes["summary"], "Сомнительное имя")

    def test_joined_and_repeated_balloons(self):
        def region(text, x):
            return dict(text=text, box=[x,0,x+40,70], confidence=.99)
        a = region("今天已经有点晚", 15)
        b = region("明天再来吧", 76)
        joined = region(a["text"]+b["text"], 35)
        accepted, held = align.grounded_readings([a,a,joined], [a,b])
        self.assertEqual(accepted, [a])
        self.assertEqual({q["reason"] for q in held}, {"joined-ocr","repeat-vision"})
        other = region(a["text"], 160)
        accepted, _ = align.grounded_readings([other,a], [a,other])
        self.assertEqual(len(accepted), 2)


if __name__ == "__main__":
    unittest.main()
