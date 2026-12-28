"""Translation contracts. Synthetic data only, no inference or downloads."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"engine"),str(ROOT/"tools")]
import translate
from mip import translation_align as align
from mip import translation_export as export
from mip import translation_job as jobs
from mip import translation_letter as letter
from mip import translation_quality as qa
from mip import translation_scan as scan
from mip import translation_story as story
from mip.knowledge import Knowledge
from mip.runtime import digest


class Translation(unittest.TestCase):
    def test_numeric(self):
        files=sorted(map(Path,["12.jpg","02.jpg","3.jpg"]),key=translate.natural)
        self.assertEqual(translate.choose(files,"2-3,2,1"),list(enumerate(files,1)))
        for x in ("0","4","1-88888888","2-1","1,0"):
            with self.assertRaises(ValueError):
                translate.choose(files,x)

    def test_language(self):
        for s,lang in [('謝謝你啊','zh'),("Good morning!",'en'),('おはよう','ja'),
                       ('Здравствуйте','ru'),('안녕하세요','ko'),('?!','und')]:
            self.assertEqual(scan.script(s),lang)

    def test_direction(self):
        a,b,c = [dict(box=r) for r in [[0,0,45,20],[134,4,185,40],[5,90,90,130]]]
        self.assertEqual(align.sequence([c,b,a],"rtl"),[b,a,c])
        self.assertEqual(align.sequence([c,b,a],"ltr"),[a,b,c])
        self.assertEqual(align.panel_id(a["box"],[dict(rect=[0,0,60,60])]),1)

    def test_vision_alone_cannot_erase(self):
        rgb=np.full((120,120,3),255,"uint8")
        raw=dict(lines=[],panel_map=[],sha="abc",size=[120,120])
        answer=dict(blocks=[dict(text="New text",box=[20,10,555,345]),
                            dict(text="Bad",box=[0,0,4000,4000])])
        p=align.combine(raw,rgb,answer,1)
        self.assertEqual(len(p["blocks"]),1)
        b=p["blocks"][0]
        self.assertEqual(b["hold"],"location")
        b["translation"]="Тест"
        out,mask,meta=letter.compose(rgb,[b],{})
        self.assertFalse(mask.any())
        self.assertTrue(np.array_equal(out,rgb))

    def test_invalid_key_or_missing(self):
        rows=[dict(id="01",source="Test")]
        self.assertRaises(ValueError,story.validate,rows,{"02":"Увы"})
        self.assertRaises(ValueError,story.validate_answer,'{}',rows,"ru")
        self.assertRaises(ValueError,story.validate_answer,'{"01":["x"]}',rows,"ru")

    def test_glossary_and_context(self):
        pages=[dict(number=i,blocks=[dict(id=str(i),source="生日明明",ocr="生日明明")]) for i in [3,4,5]]
        self.assertEqual(len(qa.collect(pages)),3)
        terms=[dict(source="明明")]
        self.assertFalse(qa.glossary(pages[:1],terms))
        self.assertEqual(len(qa.glossary(pages,terms)),1)
        pages[0]["blocks"][0]["kind"]="sound"
        self.assertFalse(qa.glossary(pages[:2],terms))
        self.assertEqual(story.targets(pages,0),["","生日明明"])
        self.assertEqual(story.targets(pages,2),["生日明明",""])

    def test_grammar(self):
        self.assertTrue(qa.ending_change("Что ты загадала?","Что ты загадал?"))
        self.assertFalse(qa.ending_change("Я наслажусь!","Я насладюсь!"))
        self.assertFalse(qa.ending_change("Не пришёл?","Пришёл?"))
        p=dict(blocks=[dict(id="x",speaker="А",kind="speech",translation="Ты знала об этом в 21 год?")])
        prompt,rows=qa.proof_prompt(p)
        for text in ["2. Ты знал об этом в 21 год?","1. Ты знал об этом в 25 год?",
                     "1. Ты не знал об этом в 21 год?",""]:
            self.assertEqual(qa.proofread(lambda *a,**k:text,prompt,rows),{})
        self.assertEqual(qa.proofread(lambda *a,**k:"1. А: Ты знал об этом в 21 год?",prompt,rows),
                         {"x":"Ты знал об этом в 21 год?"})

    def test_cache_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            cache=jobs.Cache(Path(d))
            cache.get("stage",["a"],lambda:1)
            self.assertEqual(cache.get("stage",["a"],lambda:2),1)
            one=next(Path(d).rglob("*.json"))
            jobs.put(one,dict(jobs.read(one),value=9))
            self.assertRaises(ValueError,cache.get,"stage",["a"],lambda:2)
            self.assertEqual(cache.get("stage",["b"],lambda:2),2)

    def test_art_and_mask_veto(self):
        rgb=np.full((160,160,3),255,"uint8")
        rgb[50:70,51:60,1:]=0
        box=[50,50,80,70]
        self.assertIsNone(letter.ground(rgb,box,[box],False,[])[0])
        with tempfile.TemporaryDirectory() as d:
            out=rgb.copy()
            out[1,2]=0
            png=Path(d)/"out.png"
            export.store_png(png,out)
            mask=np.zeros((160,160),"uint8")
            self.assertRaises(ValueError,export.verify,png,rgb,mask)
            mask[1,2]=255
            self.assertEqual(export.verify(png,rgb,mask)["changed"],1)

    def test_export_offline(self):
        with tempfile.TemporaryDirectory() as d,patch.object(export.models,"assets",return_value={}):
            root=Path(d)
            (root/"tools").mkdir()
            (root/"tools/translation.html").write_bytes((ROOT/"tools/translation.html").read_bytes())
            book=root/"input/translate/one"
            book.mkdir(parents=True)
            src=book/"3.png"
            Image.new("RGB",(90,120),"white").save(src)
            page=dict(file=src.name,sha256=digest(src),number=3,size=[90,120],language="en",
                      panels=[],blocks=[],story=dict(summary="</script><script>bad()</script>"))
            dest=root/"Result/demo"
            view=export.publish(root,book,[page],"ru",{},dest)
            self.assertNotIn("<script>bad()",view.read_text(encoding="utf-8"))
            self.assertEqual(digest(src),digest(dest/"Source/003.png"))
            db=Knowledge(root/"Logs/platform/knowledge.sqlite3")
            item=db.get("input/translate/one","translation.dialogue",digest(src)+":ru:3")
            self.assertEqual(item.status,"hypothesis")
            self.assertRaises(FileExistsError,export.publish,root,book,[page],"ru",{},dest)
            self.assertRaises(ValueError,export.publish,root,book,[page],"ru",{},book/"bad")


if __name__=="__main__":
    unittest.main()
