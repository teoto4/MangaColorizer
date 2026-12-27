"""Only generated temporary folders and neutral colour samples are used."""
from pathlib import Path
import tempfile
import sys
import unittest

from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parent))
import fusion_export as export


class IndependentCopy(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name).resolve()
        self.area=self.root/'staging'
        self.library=self.root/'shelf'
        self.area.mkdir()
        self.library.mkdir()
        self.files=[]
        for i in [1,2,10]:
            path=self.root/f'{i}.png'
            Image.new('RGB',(42,88),(160+i,152,183)).save(path)
            self.files.append((path,export.digest(path),[42,88]))
        self.book='Тест 01'

    def copy(self):
        return export.transfer(self.area,self.library,self.book,self.files)

    def test_scoped_copy_and_idempotent_profile(self):
        self.assertEqual(self.copy(),'copied')
        dest=self.library/self.book
        self.assertEqual(sorted(z.name for z in dest.iterdir()),['1.png','10.png','2.png'])
        self.assertEqual(list(self.area.iterdir()),[])
        profile=dest/'manga-sync.profile.json'
        profile.write_bytes(b'{"example": true}')
        self.assertEqual(self.copy(),'existing')
        self.assertEqual(profile.read_bytes(),b'{"example": true}')
        original=self.files[0][0]
        self.assertFalse((dest/original.name).samefile(original))

    def test_conflict_never_overwrites_or_merges(self):
        dest=self.library/self.book
        dest.mkdir()
        page=dest/'1.png'
        page.write_bytes(b'existing')
        with self.assertRaises(ValueError):
            self.copy()
        self.assertEqual(page.read_bytes(),b'existing')
        self.assertEqual(len(list(dest.iterdir())),1)

    def test_reject_edited_page(self):
        self.copy()
        changed=self.library/self.book/'10.png'
        changed.write_bytes(b'changed')
        with self.assertRaises(ValueError):
            self.copy()
        self.assertEqual(changed.read_bytes(),b'changed')

    def test_incomplete_or_corrupt_does_not_appear(self):
        self.files[2][0].write_bytes(b'invalid')
        with self.assertRaises(ValueError):
            self.copy()
        self.assertEqual(list(self.library.iterdir()),[])

    def test_wrong_dimensions_do_not_appear(self):
        self.files[-1][2][0]+=1
        with self.assertRaises(ValueError):
            self.copy()
        self.assertEqual(list(self.library.iterdir()),[])

    def test_bad_directory_names_are_blocked(self):
        for name in ('','.hidden','..','../bad','x/y','x:y','x'+chr(92)+'y','x.'):
            with self.assertRaises(ValueError):
                export.component(name)

    def test_exclude_mixed_tests_and_keep_colour_book(self):
        rows=[dict(folder=str(k),book='A' if k<3 else 'B',colour=k>=3) for k in range(1,5)]
        groups=export.collections(rows,{'1':['1'],'2':['2']})
        self.assertEqual(list(groups),['B'])
        self.assertIn('оригинал',export.title('B',groups['B']))
        self.assertIn('FLUX-MOSS',export.title('A',rows[:2]))

    def test_no_empty_directory(self):
        self.files.clear()
        with self.assertRaises(ValueError):
            self.copy()


if __name__=='__main__':
    unittest.main()
