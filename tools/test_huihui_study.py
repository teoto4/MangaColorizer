"""Synthetic fixtures only. No weights, network, GPU or real pages."""
from pathlib import Path
import copy
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parent))
import huihui_study as h
import huihui_chapter as book
import huihui_panel_memory as control
import huihui_review as desk


def description(n):
    return {k:[k+str(n)] if k in ('cast','panels') else k+str(n) for k in h.FIELDS}


def fake_reply(n):
    return dict(text=json.dumps(description(n)), finish='stop', usage={})


class Reading(unittest.TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root=Path(td.name)
        p=patch.object(h,'ROOT',self.root)
        p.start()
        self.addCleanup(p.stop)
        self.work=self.root/'Logs/lesson'
        self.work.mkdir(parents=True)
        (self.root/'input').mkdir()
        rows={}
        groups={k:[] for k in h.STAGES}
        for i,k in enumerate(['sample','ref','val','one','first','second']):
            name=self.root/'input'/(k+'.png')
            Image.new('L',(12,12),color=i+10).save(name)
            item=h.identify(name)
            item['dh']=hex(((1<<32)-1)<<(32*i))
            rows[k]=dict(path='input/'+name.name,**item)
            groups[h.STAGES[min(i,4)]].append(k)
        self.doc=dict(groups=groups,files=rows)
        h.put(self.work/'protocol.json',self.doc)
        self.proof={'seed':12}
        self.calls=[]
        self.mode='structured'
        self.system=h.policy(self.work,self.mode,self.doc)

    def fake(self,q,**kw):
        self.calls.append((q,kw))
        return fake_reply(len(self.calls))

    def infer(self,stage):
        return h.infer(self.work,self.doc,stage,self.mode,self.fake,self.proof,self.system)

    def test_splits(self):
        h.check_split(self.doc)
        for field in ('pixels','dh'):
            doc=copy.deepcopy(self.doc)
            doc['files']['first'][field]=doc['files']['ref'][field]
            with self.assertRaises(ValueError):
                h.check_split(doc)
        self.doc['groups']['examples'].append('first')
        with self.assertRaises(ValueError):
            h.check_split(self.doc)

    def test_lesson_is_whitelisted(self):
        key='val'
        h.put(self.work/'visual-examples.json',[
            dict(key=key,source=self.doc['files'][key]['sha256'],question='?',response=description(0))])
        with self.assertRaises(ValueError):
            h.lesson(self.work,self.doc)

    def test_reject_swapped_source(self):
        f=self.root/'input/first.png'
        f.write_bytes((self.root/'input/second.png').read_bytes())
        with self.assertRaises(ValueError):
            self.infer('chapter')
        self.assertFalse(self.calls)

    def test_valid_lesson(self):
        k='sample'
        h.put(self.work/'visual-examples.json',[
            dict(key=k,source=self.doc['files'][k]['sha256'],question='?',response=description(0))])
        pairs=h.lesson(self.work,self.doc)
        self.assertEqual(len(pairs),1)
        self.assertEqual(json.loads(pairs[0][2]),description(0))

    def test_format_rejections(self):
        row=fake_reply(1)
        row['finish']='length'
        with self.assertRaises(ValueError):
            h.answer(dict(reply=row))
        for bad in (dict(panels=[]),dict(story=''),dict(cast=[2]),dict(panels='X')):
            row=fake_reply(1)
            row['text']=json.dumps({**description(1),**bad})
            with self.assertRaises(ValueError):
                h.answer(dict(reply=row))
        self.assertEqual(set(h.shape()['required']),set(h.FIELDS))

    def test_chronological_only(self):
        h.put(self.work/'assistant/first.json',dict(description=description(99)))
        h.put(self.work/'exam.json',dict(questions=['secret'],answers=['solution']))
        self.assertTrue(self.infer('chapter'))
        self.assertTrue(self.infer('singles'))
        self.assertNotIn('story1',self.calls[0][0])
        self.assertIn('story1',self.calls[1][0])
        self.assertNotIn('story1',self.calls[2][0])
        for prompt,kwargs in self.calls:
            self.assertNotIn('story99',prompt)
            self.assertNotIn('secret',prompt)
            self.assertNotIn('solution',prompt)
            self.assertEqual(kwargs['structured'],h.shape())
        self.infer('chapter')
        self.assertEqual(len(self.calls),3)
        self.proof['seed']=13
        with self.assertRaises(ValueError):
            self.infer('chapter')

    def test_stop(self):
        (self.work/'STOP').touch()
        self.assertFalse(self.infer('chapter'))
        self.assertEqual(self.calls,[])

    def test_ledger(self):
        rows=[description(i) for i in range(40)]
        ledger=book.ledger(rows)
        self.assertEqual(len(json.loads(ledger)),40)
        self.assertIn('anchor39',ledger)
        self.assertNotIn('prompt1',ledger)
        self.assertNotIn('palette1',ledger)
        mem=h.context(rows)
        self.assertIn('anchor0',mem)
        self.assertIn('palette0',mem)
        self.assertIn('story39',mem)
        self.assertNotIn('story29',mem)

    def test_no_overwrites(self):
        p=self.work/'text.txt'
        t=book.file_text('t','s','n',[description(1)],['first'])
        book.save_text(p,t)
        self.assertIn('panels1',p.read_text('utf-8-sig'))
        with self.assertRaises(FileExistsError):
            book.save_text(p,t+'!')
        with self.assertRaises(FileExistsError):
            h.put(self.work/'protocol.json',{})

    def test_original_links_are_relative_and_escaped(self):
        self.assertEqual(desk.relative(self.work,self.root/'input/a #%.png'),'../../input/a%20%23%25.png')

    def test_flag_repeated_retellings(self):
        a = dict(story='Девушка положила письмо на стол и вышла из комнаты в пустой длинный коридор.', anchor='коротко')
        b = dict(a,story=a['story'].replace('стол','стул'))
        self.assertEqual(desk.trace_previous(b,[]),[])
        self.assertFalse(desk.trace_previous(b,[('book-01',a)])[0]['exact'])
        self.assertTrue(desk.trace_previous(a,[('book-01',a)])[0]['exact'])
        small=dict(a,story='Она вышла в коридор.')
        self.assertFalse(desk.trace_previous(small,[('book-01',small)]))

    def test_contamination(self):
        lesson=dict(prompt='This is an example of a long instruction to copy only in a test.',
                    palette='красный #AA1100')
        current=dict(prompt=lesson['prompt'],palette='цвет #AA1100 и #AB1234')
        trace=desk.trace_examples(current,[('one',lesson)])
        self.assertEqual(trace['codes'],2)
        self.assertEqual(trace['from_examples'],1)
        self.assertTrue(trace['matches'][0]['exact'])
        self.assertFalse(desk.trace_examples(dict(current,prompt='No.'),[('one',lesson)])['matches'])

    def test_control_uses_its_own_panel_records_only(self):
        x=description(1)
        x['panels']=['first panel','second panel']
        self.assertEqual(json.loads(control.panels([x])),[[1,x['panels']]])
        x['story']='out of scope'
        x['panels']=['Z'*2100,'X'*2200]
        result=control.panels([x]*40)
        self.assertLess(len(result),25500)
        self.assertNotIn(x['story'],result)
        self.assertEqual(len(json.loads(result)),40)

    def test_question_separation(self):
        h.put(self.work/'exam.json',dict(questions=['why?'],answers=['secret'],notes=['note']))
        self.assertEqual(book.questions(self.work),['why?'])
        self.assertNotIn('secret',json.dumps(book.questions(self.work)))

    def test_chapter_ledger_disallows_later_rewrites(self):
        # A synthetic profile replaces model files in this test only.
        self.mode='reader'
        self.proof['lesson']='lesson_hash'
        self.system=h.policy(self.work,self.mode,self.doc)
        frozen=dict(protocol=h.fingerprint(self.doc),code=h.digest(Path(h.__file__)),mode=self.mode,
                    recipe=dict(lesson='lesson_hash'),system=self.system,limit=h.LIMIT)
        h.put(self.work/'lock.json',frozen)
        with patch.object(h,'recipe',return_value=frozen['recipe']):
            self.infer('chapter')
            self.assertEqual(len(book.history(self.work)[2]),2)
            path=self.work/self.mode/'second.json'
            row=h.read(path)
            row['text']='foreign summary'
            path.write_text(json.dumps(row),encoding='utf8')
            with self.assertRaises(ValueError):
                book.history(self.work)

    def test_preserve_partial_instead_of_filling_from_reference(self):
        def partial(*a,**k):
            return dict(text='{"story":"partial"}',finish='length',usage={})
        h.infer(self.work,self.doc,'chapter',self.mode,partial,self.proof,self.system)
        self.assertEqual(h.read(self.work/self.mode/'first.json')['reply']['finish'],'length')
        text=h.read(self.work/self.mode/'second.json')['text']
        self.assertIn('Нет надёжной записи.',text)
        self.assertNotIn('partial',text)
