"""Cross-line worker tests with synthetic marks and mock OCR engines only."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).absolute().parents[1] / "engine"))
from mip import reader_splice as ru


def demo(parts=("СТЕК-", "ЛО?"), n=1):
    gray = np.full((n * len(parts) * 42, 159), 255, dtype=np.uint8)
    blocks, lines = [], []
    for _ in range(n):
        seq = []
        for word in parts:
            y = 42 * len(lines) + 1
            index = f"l{len(lines):03}"
            w = len(word) * 19
            for x in range(5, w, 19):
                gray[y : y + 18, x : x + 9] = 50
            if word.endswith("-"):
                gray[y : y + 18, w - 19 : w] = 255
                gray[y + 6 : y + 10, w - 17 : w - 3] = 72
            lines.append(
                dict(box=[0, y, w, y + 23], id=index, text=word, confidence="high", ambiguous=False)
            )
            seq.append(index)
        blocks.append(
            dict(
                line_ids=seq,
                joins=[dict(left=a, right=b, rule="line_end_hyphen") for a, b in zip(seq, seq[1:])],
            )
        )
    gray.setflags(write=False)
    return gray, lines, blocks


def run_case(data, win="Стек—ло?", pp=("СТЕК-ЛО?", "СТЕК-ЛО?"), score=0.91, check=lambda: None):
    def predict(strip, pad):
        return dict(text=pp[0 if pad == 0.08 else 1], ctc_mean=score)

    def recognize(strip):
        return dict(lines=[dict(text=win)], language="ru-RU")

    return ru.audit(*data, recognize=recognize, predict=predict, check=check)


class WordStrip(unittest.TestCase):
    def test_exact(self):
        data = demo()
        before = data[0].copy()
        self.assertEqual(
            run_case(data),
            [dict(ids=["l000", "l001"], windows=True, eslav=True, verdict="corroborated")],
        )
        self.assertTrue(np.array_equal(before, data[0]))

    def test_letters_only_from_raster(self):
        data = demo()
        images = []

        def predict(strip, pad):
            images.append(strip.copy())
            return dict(text="", ctc_mean=0.0)

        def recognize(strip):
            images.append(strip[17:-17, 17:-17].copy())
            return dict(lines=[], language="ru")

        self.assertEqual(
            ru.audit(*data, recognize=recognize, predict=predict, check=lambda: None)[0]["verdict"],
            "uncertain",
        )
        self.assertEqual(len(images), 3)
        self.assertTrue(all(np.array_equal(im, images[0]) for im in images))
        self.assertEqual(images[0].shape[0], 38)
        self.assertGreater(np.sum((images[0] < 126).sum(axis=0).astype(bool)), 50)
        self.assertTrue((np.sum(images[0] < 126, axis=0) < 12).any())

    def test_ambiguity_dash_and_question(self):
        for v in ("СТЕКЛО?", "СТЕК-ЛО!", "СТЕК-ЛО", "СТЕК-ЛО? БЫЛО", "CTEK-ЛО?", "СТЕК-ΛО?"):
            with self.subTest(v=v):
                self.assertEqual(run_case(demo(), win=v)[0]["verdict"], "conflict")
        self.assertEqual(run_case(demo(), pp=("СТЕК-ЛО?", "СТЕК-ЛО!"))[0]["verdict"], "conflict")

    def test_one_family_and_bad_scores(self):
        for value in (float("nan"), float("inf"), 0.4, 1.1, True, "1.0", None):
            self.assertEqual(run_case(demo(), score=value)[0]["verdict"], "uncertain")
        self.assertEqual(run_case(demo(), win="")[0]["verdict"], "uncertain")

    def test_no_guessing_from_partial_chains(self):
        self.assertEqual(run_case(demo(("СТЕК-", "ЛО-", "ОЧ-", "КИ"))), [])
        for name, value in (
            ("ambiguous", True),
            ("stacked", True),
            ("confidence", "low"),
            ("parent_box", [0, 10, 20, 30]),
        ):
            data = demo()
            data[1][1][name] = value
            self.assertEqual(run_case(data), [])
        data = demo()
        data[2][0]["joins"][0]["rule"] = "possible_repetition"
        self.assertEqual(run_case(data), [])
        data = demo()
        data[2][0]["line_ids"].insert(1, "skip")
        self.assertEqual(run_case(data), [])

    def test_third_line_is_required(self):
        data = demo(("РО-", "ЗО-", "ВЫЙ"))
        expected = "РО-ЗО-ВЫЙ"
        self.assertEqual(
            run_case(data, expected, (expected, expected))[0]["verdict"], "corroborated"
        )
        self.assertEqual(run_case(data, expected, (expected, "РО-ЗО-"))[0]["verdict"], "conflict")

    def test_separated_and_bad_boxes(self):
        for rect in (
            [110, 43, 157, 65],
            [-1, 43, 34, 65],
            [1, 1, 44, 12],
            [0, 61, 33, 83],
            [0, 43, 33, 90],
        ):
            data = demo()
            data[1][1]["box"] = rect
            self.assertEqual(run_case(data), [])
        g, lines, blocks = demo()
        self.assertEqual(run_case((np.full_like(g, 255), lines, blocks)), [])

    def test_limit_no_repeats(self):
        self.assertEqual(len(run_case(demo(n=ru.LIMIT + 3))), ru.LIMIT)
        g, lines, blocks = demo()
        self.assertEqual(len(run_case((g, lines, blocks * 2))), 1)

    def test_cancellation(self):
        count = 0

        def check():
            nonlocal count
            count += 1
            if count >= 3:
                raise InterruptedError

        with self.assertRaises(InterruptedError):
            run_case(demo(), check=check)


if __name__ == "__main__":
    unittest.main()
