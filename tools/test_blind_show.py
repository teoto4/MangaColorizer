"""Portable synthetic tests, no model imports, production inputs or network."""
from collections import Counter
import contextlib
import io
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, ImageChops

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import blind_show as show


def cli(*args):
    with patch.object(sys, "argv", ["blind_show.py", *map(str, args)]), contextlib.redirect_stderr(io.StringIO()):
        return show.cli()


def read(path):
    return show.decode(path.read_bytes())


def fixture(root, counts=(10, 10)):
    paths, plan = {}, []
    inputs = root/"images"
    inputs.mkdir(parents=True)
    for i, count in enumerate(counts):
        tag = f"synthetic{i}"
        paths[tag] = {}
        for j, name in enumerate(show.COLS):
            if name == "context":
                paths[tag][name] = paths[tag]["precise"]
                continue
            path = inputs/(tag+"-"+name+".png")
            with Image.new("RGB", (148, count*47), (15+j*33, 75+i*20, 100)) as im:
                for k in range(count):
                    im.putpixel((2, k*47+1), (255, 35, k))
                    im.putpixel((145, k*47+45), (255, 0, k))
                im.save(path)
            paths[tag][name] = path.relative_to(root).as_posix()
        for k in range(count):
            plan.append(dict(file=tag, key=f"{tag}-{k}", page=show.digest(root/paths[tag]["scan"]),
                             series=f"study{i%2}", rect=[2, k*47+1, 146, k*47+46]))
    show.create(root/"files.json", paths)
    show.create(root/"labels.json", dict(plan=plan))
    return paths, plan


class ShowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.source = Path(tmp.name)
        cls.paths, cls.plan = fixture(cls.source)
        cls.h = cli("prepare", cls.source/"files.json", cls.source/"labels.json", cls.source/"trial",
                    "--seen", "study0", "--expected", 20)["lock"]

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)/"relocated"
        shutil.copytree(self.source, self.root)
        self.out = self.root/"trial"
        self.pub = read(self.out/"public"/"manifest.json")
        self.keys = sorted(self.pub["panels"])
        self.good = [[k, ["111"]*5] for k in self.keys]
        self.expect = ["--expect", self.h]

    def test_native_geometry_after_relocation(self):
        self.assertEqual(len(self.pub["sheets"]), 7)
        for name, count in zip(sorted(self.pub["sheets"]), [3]*6+[2]):
            with Image.open(self.out/"public"/name) as sheet:
                self.assertEqual(sheet.size, (1710, count*(show.BAR+285)))
        secret = read(self.out/"private"/"seal.json")
        p = secret["plan"][0]
        key = p["id"]
        for scale in (1, 2):
            path = self.out / cli("zoom", self.out, key, scale, *self.expect)
            self.assertEqual(show.zoom(self.out, key, scale, self.h), path)
            self.assertEqual(show.digest(path), self.pub["panels"][key]["zoom"][str(scale)])
            with Image.open(path) as sheet:
                w, h = 144*scale, 45*scale
                self.assertEqual(sheet.size, (3*w, 2*(h+show.BAR)))
                for i, name in enumerate(["scan", *secret["order"][key]]):
                    x, y = (i%3)*w, (i//3)*(show.BAR+h)+show.BAR
                    with Image.open(self.root/self.paths[p["file"]][name]) as im:
                        expected = im.crop(p["rect"]).resize((w, h), Image.Resampling.NEAREST)
                        actual = sheet.crop((x, y, x+w, y+h))
                        self.assertIsNone(ImageChops.difference(actual, expected).getbbox())

    def test_public_view_has_no_input_names(self):
        public_objects = [self.pub, read(self.out/"lock.json"), show.status(self.out, self.h)]
        self.assertEqual(self.keys, [f"P{i:02}" for i in range(1, 21)])
        for text in (*show.COLS, "synthetic", "study0", "study1", str(self.root), "order"):
            self.assertNotIn(text, str(public_objects))
        for path in (self.out/"public").glob("*.png"):
            with Image.open(path) as im:
                self.assertEqual(im.info, {})

    def test_preflight_seal_and_batches(self):
        with self.assertRaises(ValueError):
            show.finish(self.out, self.h, self.h)
        with self.assertRaises(ValueError):
            show.status(self.out, "f"*64)
        k = self.keys[1]
        duplicate = self.pub["panels"][k]["equal"][0]
        self.assertEqual(len(duplicate), 2)
        scores = ["010"]*5
        scores[show.LETTERS.index(duplicate[0])] = "100"  # same total but different axes
        for wrong in [[k, scores], [k, ["111"]*4], [k, ["130"]*5], self.good[0]]:
            with self.assertRaises(ValueError):
                show.record(self.out, [self.good[0], wrong], self.h)
            self.assertEqual(show.status(self.out, self.h)["locked"], 0)
        first = cli("rate", self.out, "P01", *(["111"]*5), *self.expect, "--previous", self.h)
        second = cli("batch", self.out, "P02=111,111,111,111,111", "P03=111,111,111,111,111",
                     *self.expect, "--previous", first["receipt"])
        with self.assertRaises(ValueError):
            show.record(self.out, self.good[2:], self.h)
        with self.assertRaises(ValueError):
            show.record(self.out, self.good[3:], self.h, first["receipt"])
        self.assertEqual(cli("status", self.out, *self.expect)["last"], second["receipt"])
        show.create(self.root/"vote.json", dict(self.good[3:]))
        last = cli("batch", self.out, "@"+str(self.root/"vote.json"), *self.expect,
                   "--previous", second["receipt"])
        with self.assertRaises(ValueError):
            show.finish(self.out, self.h, second["receipt"])
        meta = cli("finish", self.out, *self.expect, "--receipt", last["receipt"])
        data = read(self.out/meta["analysis"])
        self.assertEqual(len(data["comparisons"]), 7)
        stats = data["comparisons"]["candidate-vs-precise"]["stats"]["as_scored"]
        self.assertEqual(stats["all"]["overall"]["ties"], 20)
        self.assertEqual(stats["unseen_only"]["overall"]["ties"], 10)
        self.assertEqual(data["axes"]["candidate"], [20]*3)
        with self.assertRaises(ValueError):
            show.record(self.out, self.good[:1], self.h)
        with self.assertRaises(ValueError):
            show.finish(self.out, self.h, last["receipt"])

    def test_nonconstant_decoding(self):
        secret = read(self.out/"private"/"seal.json")
        digits = dict(candidate="222", legacy="012", reference="202", precise="112", context="112")
        votes = [[k, [digits[m] for m in secret["order"][k]]] for k in self.keys]
        receipt = show.record(self.out, votes, self.h)["receipt"]
        show.finish(self.out, self.h, receipt)
        pairs = read(self.out/"results"/"candidate-vs-precise.json")
        self.assertTrue(all(r["candidate"] == 6 and r["precise"] == 4 for r in pairs))
        result = read(self.out/"results"/"analysis.json")
        self.assertEqual(result["axes"]["legacy"], [0, 20, 40])
        self.assertEqual({r["key"] for r in pairs}, {r["key"] for r in self.plan})

    def test_corruption(self):
        show.record(self.out, self.good[:1], self.h)
        vote = self.out/"votes"/"0001.json"
        vote.write_bytes(vote.read_bytes().replace(b'"111"', b'"221"'))
        with self.assertRaises(ValueError):
            show.status(self.out, self.h)
        path = self.out/"public"/"sheet-01.png"
        path.write_bytes(b"bad")
        with self.assertRaises(ValueError):
            show.zoom(self.out, self.keys[0], 1, self.h)

    def test_changed_sources_block_reveal(self):
        receipt = show.record(self.out, self.good, self.h)["receipt"]
        (self.root/self.paths["synthetic0"]["candidate"]).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            show.finish(self.out, self.h, receipt)
        self.assertFalse((self.out/"results").exists())

    def test_changed_plan_and_private_seal(self):
        (self.root/"labels.json").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            show.zoom(self.out, "P01", 1, self.h)
        (self.out/"private"/"seal.json").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            show.record(self.out, self.good, self.h)

    def test_size_and_path_checks(self):
        for bad in (19, 21, 51):
            with self.assertRaises(ValueError):
                show.check_plan(self.paths, self.plan, bad, None)
        with self.assertRaises(ValueError):
            cli("prepare", self.root/"files.json", self.root/"labels.json", self.root/"wrong")
        self.assertFalse((self.root/"wrong").exists())
        for unsafe in ("../image.png", "/image.png", "X:/image.png", "//network/image", "a\\b", "a:b"):
            with self.assertRaises(ValueError):
                show.image_path(self.root, unsafe)
        with self.assertRaises(ValueError):
            show.check_plan(self.paths, [*self.plan[:-1], self.plan[0]], 20, None)

    def test_all_supported_layouts(self):
        for size in range(20, 51):
            groups = list(show.sheet_groups(size))
            self.assertEqual(sum(groups), size)
            self.assertTrue(set(groups) <= {2, 3})

    def test_standard_library_for_ballots_and_analysis(self):
        with patch.dict(sys.modules, {"PIL": None, "PIL.Image": None}):
            receipt = show.record(self.out, self.good, self.h)["receipt"]
            self.assertEqual(show.status(self.out, self.h)["locked"], 20)
            self.assertEqual(show.finish(self.out, self.h, receipt)["revealed"], 20)

    def test_transparent_key_is_not_a_valid_flat_input(self):
        row = dict(self.plan[0], id="P01")
        source = self.root/self.paths["synthetic0"]["scan"]
        with Image.new("RGB", (148, 470), (12, 34, 56)) as im:
            im.save(source, transparency=(12, 34, 56))
        with self.assertRaises(ValueError):
            show.tiles(row, self.paths["synthetic0"], self.root, show.METHODS, self.root)

    def test_default_fifty_balanced(self):
        root = self.root/"sample"
        fixture(root, (5,)*10)
        out = root/"trial"
        h = cli("prepare", root/"files.json", root/"labels.json", out)["lock"]
        secret = read(out/"private"/"seal.json")
        orders = list(secret["order"].values())
        self.assertEqual(len(set(map(tuple, orders))), 50)
        self.assertEqual(list(show.sheet_groups(50)), [3]*16+[2])
        for col in zip(*orders):
            self.assertEqual(set(col), set(show.METHODS))
            self.assertEqual(set(Counter(col).values()), {10})
        receipt = show.record(out, [[k, ["111"]*5] for k in secret["order"]], h)["receipt"]
        self.assertEqual(show.finish(out, h, receipt)["revealed"], 50)


if __name__ == "__main__":
    unittest.main()
