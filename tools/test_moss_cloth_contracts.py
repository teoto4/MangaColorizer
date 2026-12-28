"""Provenance and grouping checks with artificial hashes, no user data or GPU."""
import json
from pathlib import Path
import tempfile
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from mip import cloth_contracts as rules,cloth_cast
from mip.runtime import digest


def write(folder,name,record):
    path=folder/name
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(record),encoding='utf8')
    return path


class Archive(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home=self.home=Path(tmp.name)
        parent=self.source=dict(split={p:[dict(sha256=p)]for p in ('train','test','validation')},
                                pairs=[dict(source=dict(sha256='train'),group='train')])
        self.base=base=write(home,'prior.json',parent)
        self.adapter=home/'current'
        self.index=dict(parent=dict(sha256=digest(base)),**parent)
        write(self.adapter,'set.json',self.index)
        self.profile=dict(study=dict(sha256=digest(base)),train=['train'])

    def test_exclude_unmatched_profiles(self):
        self.assertEqual({'train'},rules.study_match(self.profile,self.adapter,self.base))
        for override in [dict(parent=dict(sha256='foreign')),dict(split={}),
                         dict(pairs=[dict(source=dict(sha256='validation'),group='train')])]:
            write(self.adapter,'set.json',dict(self.index,**override))
            self.assertRaises(ValueError,rules.study_match,self.profile,self.adapter,self.base)

    def test_mixing_decoder_rejected(self):
        adapter=self.adapter
        cache=write(adapter,'cache/cache.json',dict(source=digest(adapter/'set.json')))
        validation=write(adapter,'calibration.json',dict(source=digest(self.base)))
        head=write(adapter,'decoder/head.json',dict(cache=digest(cache)))
        proof=dict(cache=dict(sha256=digest(validation)),decoder=dict(sha256=digest(head)))
        write(adapter,'axes/proof.json',proof)
        spec=dict(cache=digest(cache),head=dict(proof=digest(head)))
        args=(adapter,adapter,Path('decoder'),Path('axes'),spec)
        rules.colour_match(*args)
        write(adapter,'calibration.json',dict(source='foreign'))
        self.assertRaises(ValueError,rules.colour_match,*args)
        write(adapter,'calibration.json',dict(source=digest(self.base)))
        write(adapter,'decoder/head.json',dict(cache='other'))
        self.assertRaises(ValueError,rules.colour_match,*args)

    def test_no_colour_borrowing_after_weak_face_disagreement(self):
        ids=[11,15,21,24,28]
        data={idx:{1:dict(portrait_tone=c)}for idx,c in zip(ids,[36,112,123,128,119])}
        links={(a,1):dict(track=3,score=.08 if not a else .045,
                         votes=[[i,1,.05]for i in range(len(ids))if i!=a])for a in range(len(ids))}
        keep=cloth_cast.veto_lookalikes(ids,data,links)
        self.assertNotIn((0,1),keep)
        self.assertEqual(4,len(keep))
        for value in keep.values():
            self.assertNotIn(0,[v[0]for v in value['votes']])
        data[11][1]['portrait_tone']=117
        self.assertEqual(links,cloth_cast.veto_lookalikes(ids,data,links))


if __name__=='__main__':
    unittest.main()
