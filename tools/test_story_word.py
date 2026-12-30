import hashlib
import io
import unittest

import numpy as np
from PIL import Image

from story_word import recover


def encoded(pixels):
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, format='PNG')
    return buf.getvalue()


def digest(data):
    return hashlib.sha256(data).hexdigest()


class ReviewTest(unittest.TestCase):
    def setUp(self):
        self.src = np.full((800, 700, 3), 255, dtype='uint8')
        self.box = [40, 50, 64, 68]
        self.src[54:64, 47:49] = 4
        self.src[54:64, 55:57] = 4
        self.src[54:56, 47:57] = 4
        self.raw = self.src.copy()
        self.raw[56:64, 47:57] = 255
        self.raw[56:64, 51:53] = 5
        self.raw[300:355] = [110, 30, 240]

    def compare(self, **args):
        a,b = encoded(self.src),encoded(self.raw)
        opts = dict(source_hash=digest(a), raw_hash=digest(b), box=self.box)
        return recover(a,b,**(opts|args))

    def test_exact_paste_only_inside(self):
        data,info = self.compare()
        got = np.array(Image.open(io.BytesIO(data)))
        expected = self.raw.copy()
        expected[50:68,40:64] = self.src[50:68,40:64]
        np.testing.assert_array_equal(got,expected)
        self.assertEqual(info['page'],digest(data))
        self.assertEqual(info['changed'],48)
        self.assertEqual(info['outside'],0)
        self.assertEqual((data,info),self.compare())

    def test_review_bound_to_both_files(self):
        for key in ('source_hash','raw_hash'):
            with self.assertRaises(ValueError):
                self.compare(**{key:'0'*64})

    def test_refuse_shift(self):
        self.src = np.roll(self.src,4,axis=1)
        with self.assertRaisesRegex(ValueError,'shifted'):
            self.compare()

    def test_reject_color_or_clipped_letter(self):
        self.src[55,50] = [123,5,0]
        with self.assertRaises(ValueError):
            self.compare()
        self.src[55,50] = 4
        with self.assertRaises(ValueError):
            self.compare(box=(47,50,64,68))

    def test_reject_same_text_or_resolution_mismatch(self):
        self.src = self.raw.copy()
        with self.assertRaisesRegex(ValueError,'identical'):
            self.compare()
        self.src = self.src[1:]
        with self.assertRaisesRegex(ValueError,'aligned'):
            self.compare()

    def test_invalid_box(self):
        for box in ([],None,[-1,0,9,13],[True,1,55,33],[40,50,65,68.],
                    [30,40,80,74],[20,12,30,34],[1,1,2,2],[5,4,8,900]):
            with self.subTest(box=box), self.assertRaises(ValueError):
                self.compare(box=box)
