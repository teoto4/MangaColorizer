"""Supplementary frozen-outputs control: can the same model tell the story from panel evidence?"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import huihui_chapter as book
from huihui_chapter import h


def panels(rows):
    # Only the model's own panels are visible. Never supply an assistant synopsis or an answer key.
    evidence=[[i, r.get('panels',[])] for i,r in enumerate(rows,1)]
    raw=json.dumps(evidence,ensure_ascii=False,separators=(',',':'))
    if len(raw)>25500:
        # Keep every position when length needs bounding, without preferring the first panels.
        per_page=23600//max(len(evidence),1)
        evidence=[[i,[s[:per_page//max(len(parts),1)] for s in parts]] for i,parts in evidence]
    return json.dumps(evidence,ensure_ascii=False,separators=(',',':'))


def control(work):
    doc,lock,rows,ids=book.history(work)
    exam=book.questions(work)
    standard=h.read(work/'memory-test.json')
    if standard['inputs']!=ids or standard['questions']!=exam:
        raise ValueError('Different baseline inputs')
    evidence=panels(rows)
    existing=h.read(work/'retell.raw.json')['proof']
    logfile=work/('evidence-'+str(time.time_ns())+'.log')
    budget=256 if lock['mode']=='focus' else 0
    with logfile.open('xb') as f, h.worker(h.ROOT,'vision',log=f,vision_profile=lock['model'],
                                          review_budget=budget) as (run,proof):
        if existing!=proof:
            raise ValueError('Different weights or sampling settings')
        story=book.task(work/'retell-panels.raw.json',run,proof,ids,book.RETELL,evidence,2130)['story']
        qtext=evidence+'\nВопросы\n'+json.dumps(exam,ensure_ascii=False)
        answers=book.task(work/'quiz-panels.raw.json',run,proof,ids,book.QUIZ,qtext,1990)['answers']
    if (not isinstance(story,str) or not story.strip() or not isinstance(answers,list)
           or not all(isinstance(s,str) for s in answers)):
        raise ValueError('Check original response')
    data=dict(questions=exam,answers=answers,story=story,inputs=ids)
    out=work/'panel-test.json'
    if not out.exists():
        h.put(out,data)
    if h.read(out)!=data:
        raise ValueError('Refusing to overwrite panel experiment')
    print(len(rows),len(answers),'/',len(exam),len(evidence),'characters')


def report(work,target):
    _,_,rows,ids=book.history(work)
    e=h.read(work/'panel-test.json')
    quiz=h.read(work/'quiz-panels.raw.json')
    raw=h.read(work/'retell-panels.raw.json')
    q=book.questions(work)
    if (raw['text']!=panels(rows) or quiz['text']!=raw['text']+'\nВопросы\n'+json.dumps(q,ensure_ascii=False)
            or not (ids==e['inputs']==quiz['inputs']==raw['inputs'])
            or e['story']!=json.loads(raw['reply']['text'])['story']
            or e['answers']!=json.loads(quiz['reply']['text'])['answers'] or q!=e['questions']):
        raise ValueError('Panel record mismatch')
    grade=h.read(work/'panel-review.json')
    if len(grade['notes'])!=len(q):
        raise ValueError('Missing notes')
    text=['Huihui  ·  Дополнительная проверка по кадрам',
          'Те же сканы и ответы модели. Для пересказа взяты только её покадровые описания. Файлы с постраничным анализом не менялись.',
          '',e['story'],'','СВЕРКА ПО ОРИГИНАЛУ',grade['review'],'']
    for i,question in enumerate(q):
        a=e['answers'][i] if i<len(e['answers']) else 'Нет ответа'
        text+=[str(i+1)+'. '+question,'Huihui — '+a,'Проверка — '+grade['notes'][i],'']
    book.save_text(target/'Story-Panels.txt','\n'.join(text))
    print(len(rows),len(q),h.digest(target/'Story-Panels.txt'))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('work',type=Path)
    cli.add_argument('operation',choices=('memory','report'))
    cli.add_argument('--dest',type=Path)
    a=cli.parse_args()
    base=h.local(h.ROOT/'Logs',a.work)
    if a.operation=='memory':
        control(base)
    else:
        report(base,h.local(h.ROOT/'Result',a.dest))
