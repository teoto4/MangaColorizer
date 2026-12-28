from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parent))
import moss_continuity_publish as pub
from moss_author_set import write


class TestComparison02(unittest.TestCase):
    def setUp(self):
        suite=tempfile.TemporaryDirectory()
        self.addCleanup(suite.cleanup)
        self.root=Path(suite.name)
        self.paths={}
        self.original=np.zeros((182,171),np.uint8)
        self.original[8::15]=210
        for key,image in (('scan',self.original),('final',np.repeat(self.original[:,:,None],3,axis=2)),
                          ('raw',np.zeros((84,82,3),np.uint8))):
            self.paths[key]=self.root/(key+'.png')
            Image.fromarray(image).save(self.paths[key])

    def display(self,paths):
        return pub.publish(self.root,1,'Book','page',paths,{},'set','review')

    def test_exact_png_and_legacy_comparison(self):
        payload=self.display(self.paths)
        self.assertIsNone(payload['variants']['raw']['quality'])
        self.assertEqual(payload['variants']['raw']['size'],[82,84])
        self.assertEqual(payload['variants']['final']['size'],[171,182])
        self.assertEqual((self.root/'Готовые/Book/page.png').read_bytes(),self.paths['final'].read_bytes())
        with self.assertRaises(FileExistsError):
            self.display(self.paths)

    def test_mismatched_adapter(self):
        with self.assertRaises(ValueError):
            self.display(dict(self.paths,final=self.paths['raw']))

    def test_control_pages_are_not_finished_pages(self):
        self.display(dict(self.paths,truth=self.paths['final']))
        self.assertFalse((self.root/'Готовые').exists())

    def test_gallery_escape(self):
        page=pub.pack([{'name':'</script><img src=x>'}])
        self.assertEqual(page.count('</script>'),1)
        self.assertNotIn('/*DATA*/',page)
        self.assertIn(r'\u003c/script',page)
        self.assertIn("default-src 'none'",page)
        self.assertNotIn('https://',page)

    def test_child(self):
        self.assertEqual(pub.child(self.root,'Имя с пробелами').name,'Имя с пробелами')
        for s in ('','../b','.','..','./host','sub/name','x.',' app','file:stream','a\\b'):
            with self.assertRaises(ValueError):
                pub.child(self.root,s)

    def test_changed_balance_receipt(self):
        base=self.root/'before'
        base.mkdir()
        (base/'3').mkdir()
        raw=self.paths['final']
        src={'sha256':'target'}
        rec=dict(raw={'file':'outside'},scan={},index=3,source=src)
        write(base/'setup.json',{'inputs':[rec]})
        write(base/'3/balance.json',dict(rec,setup=pub.digest(base/'setup.json')))
        with patch.object(pub,'entry',return_value={'file':'current'}):
            with self.assertRaisesRegex(ValueError,'Unmatched'):
                pub.balance(base,3,src,self.paths['scan'],raw)

    def test_witnessed_print_must_equal_source_ink(self):
        trial=self.root/'words'
        home=trial/'1'
        home.mkdir(parents=True)
        raw=self.paths['final']
        new=np.array(Image.open(raw))
        new[77,80,:]=30
        mask=np.zeros_like(self.original)
        mask[77,80]=1
        Image.fromarray(new).save(home/'colour.png')
        Image.fromarray(mask).save(home/'changes.png')
        def rec(path):
            return dict(file=str(path),sha256=pub.digest(path))
        doc=dict(index=1,scan=rec(self.paths['scan']),input=rec(raw))
        plan=self.root/'plan.json'
        write(plan,dict(pages=[doc]))
        write(trial/'setup.json',dict(version='moss-letter-1',plan=rec(plan)))
        write(home/'ready.json',dict(doc,setup=pub.digest(trial/'setup.json'),notes=dict(
            pixels=1,audit=[]),new=True,result=rec(home/'colour.png'),labels=rec(home/'changes.png')))
        with patch.object(pub,'entry',side_effect=rec),patch.object(pub,'checked',side_effect=lambda e,b:Path(e['file'])):
            with self.assertRaises(ValueError):
                pub.last_pass(trial,1,self.paths['scan'],raw,self.root,'lettering',trial)

    def test_refined_output_may_not_paint_outside_declared_regions(self):
        trial=self.root/'samples'
        trial.mkdir()
        write(trial/'setup.json',{'id':'one'})
        base=self.root/'adjust'
        home=base/'6'
        home.mkdir(parents=True)
        write(base/'setup.json',{'generated':pub.digest(trial/'setup.json')})
        raw=self.paths['final']
        new=np.array(Image.open(raw))
        new[14:24,32:42,0]=31
        Image.fromarray(new).save(home/'colour.png')
        Image.fromarray(np.zeros_like(self.original)).save(home/'regions.png')
        record=lambda p:dict(file=p.name,sha256=pub.digest(p))
        mark=dict(index=6,setup=pub.digest(base/'setup.json'),input=record(raw),scan=record(self.paths['scan']),
                  result=record(home/'colour.png'),labels=record(home/'regions.png'),notes={'pixels':100},new=True)
        write(home/'ready.json',mark)
        with patch.object(pub,'entry',side_effect=record),patch.object(
                pub,'checked',side_effect=lambda key,folder:folder/key['file']):
            with self.assertRaisesRegex(ValueError,'Unmatched'):
                pub.refinement(base,6,self.paths['scan'],raw,trial,False)


if __name__=='__main__':
    unittest.main()
