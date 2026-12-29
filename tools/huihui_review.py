"""Make a private offline reading desk. Only references the existing files, never copies scans."""
from pathlib import Path
from difflib import SequenceMatcher
import argparse
import json
import os
import re
import sys
from urllib.parse import quote

sys.path.insert(0,str(Path(__file__).resolve().parent))
from huihui_study import ROOT, STAGES, get_case, answer, read, check_split, digest, local, fingerprint

VERSION = 'reading-lab-1'


def relative(base, path):
    return quote(os.path.relpath(path, base).replace('\\','/'), safe='/-_.~')


def summary_of(page):
    return dict(story=page['synopsis'], panels=[page['panels']],
                cast=[r['name']+' · '+r['proposed'] for r in page['characters']],
                materials=page['detail']['action'], anatomy=page['detail']['anatomy'],
                wardrobe=page['detail']['garments'], palette=page['palette']+' '+page['environment'],
                uncertain=page['uncertainty'], prompt=page['prompts']['C']['text'])


def optional(path):
    return read(path) if path.is_file() else {}


def trace_examples(out, samples):
    if not out:
        return {}
    def tokens(text):
        return re.findall(r'[\w#]+',text.casefold())
    def spans(text):
        words=tokens(text)
        return {tuple(words[i:i+7]) for i in range(len(words)-6)}
    hits=[]
    prompt=spans(out['prompt'])
    colors=set(re.findall(r'#[\da-fA-F]{6}\b',out['palette'].upper()))
    reference=set()
    for key,sample in samples:
        common=prompt & spans(sample['prompt'])
        if prompt and (len(common)*2>=len(prompt) or out['prompt']==sample['prompt']):
            hits.append(dict(key=key,exact=out['prompt']==sample['prompt'],
                             fraction=round(len(common)/len(prompt),3)))
        reference.update(re.findall(r'#[\da-fA-F]{6}\b',sample['palette'].upper()))
    return dict(codes=len(colors),from_examples=len(colors & reference),matches=hits)


def trace_previous(output, trail):
    if not output:
        return []
    matches=[]
    for field in ('story','anchor'):
        current=re.findall(r'\w+',output[field].casefold())
        if len(current)<6:
            continue
        for key,row in reversed(trail[-3:]):
            other=re.findall(r'\w+',row[field].casefold())
            ratio=SequenceMatcher(None,current,other,autojunk=False).ratio()
            if ratio>=.82 and (len(current)>=12 or current==other):
                matches.append(dict(key=key,field=field,ratio=round(ratio,3),
                                    exact=row[field]==output[field]))
                break
    return matches


def assemble(work, old, target):
    protocol = read(work/'protocol.json')
    check_split(protocol)
    lock = optional(work/'lock.json')
    if lock and lock['protocol'] != fingerprint(protocol):
        raise ValueError('Different exam protocol')
    factsets = optional(work/'criteria.json').get('facts',{})
    scores = optional(work/'scores.json')
    observations = {**optional(work/'validation-notes.json'), **optional(work/'observations.json')}
    notes = optional(work/'reading.json')
    exam = optional(work/'exam.json')
    transcript = optional(work/'memory-test.json')
    data = dict(version=VERSION, groups={}, pages=[], count=0, reviews=0, scores={}, mode=lock.get('mode'),
                summary=notes, exam=exam, transcript=transcript, locked=lock.get('time'))
    data['reports']=[dict(path=name,label=label) for name,label in (
        ('Story-Assistant.txt','Независимое чтение'),
        ('Story-Panels.txt','Huihui по кадрам'),
        ('Story-Checked.txt','Проверенная история'),('Story-Huihui.txt','Как пересказала Huihui'),
        ('Audit.txt','Проверка ответов')) if (target/name).is_file()]
    data['lesson']=relative(target,work/'visual-examples.json') if (work/'visual-examples.json').is_file() else None
    data['uid']=fingerprint(protocol)
    samples=optional(work/'visual-examples.json')
    text_samples=optional(work/'examples.json')
    for stage in STAGES[1:]:
        trail=[]
        data['groups'][stage]=protocol['groups'][stage]
        for key in protocol['groups'][stage]:
            p = get_case(work,protocol,stage,key)
            source = protocol['files'][key]
            parent = work/'assistant'/(key+'.json')
            if stage in ('dev','validation'):
                b,n=key.split('-',1)
                raw = local(old,Path(b)/'Analysis'/'Pages'/(n+'.json'))
                record = read(raw)
                if record['sha256']!=source['sha256']:
                    raise ValueError('Reference mismatch')
                teacher = summary_of(record)
                teacher_link = relative(target,raw)
            elif parent.is_file():
                record = read(parent)
                if record['source']!=source['sha256']:
                    raise ValueError('Review mismatch')
                teacher = record['description']
                teacher_link = relative(target,parent)
            else:
                teacher,teacher_link = {}, None
            row = dict(key=key, stage=stage, path=relative(target,p), size=source['size'], assistant=teacher,
                       teacherFile=teacher_link, variants={}, facts=factsets.get(key,[]), grades=scores.get(key,{}),
                       note=observations.get(key,''))
            for label in ('plain','rules','guided','focus','structured','reader','uncued'):
                path = work/label/(key+'.json')
                if not path.is_file():
                    continue
                r=read(path)
                if r['source']!=source['sha256'] or r['key']!=key:
                    raise ValueError('Response source mismatch')
                if stage in ('chapter','singles') and label!='uncued':
                    if not lock or r['system']!=lock['system'] or label!=lock['mode']:
                        raise ValueError('Changed method after lock')
                if 'protocol' in r and r['protocol'] != fingerprint(protocol):
                    raise ValueError('Changed protocol')
                try:
                    parsed = answer(r)
                except (KeyError,ValueError,TypeError):
                    parsed = None
                raw = r['reply']['text']
                refs=[]
                if label in ('focus','structured','reader'):
                    refs=[(ex['key'],ex['response']) for ex in samples]
                elif label=='guided':
                    refs=zip(protocol['groups']['examples'],text_samples)
                row['variants'][label]=dict(parsed=parsed, raw=raw, seconds=r['elapsed'], usage=r['reply']['usage'],
                        trace=trace_examples(parsed,refs),
                        repeats=trace_previous(parsed,trail) if stage=='chapter' and label==data['mode'] else [],
                        finish=r['reply']['finish'], metadata=relative(target,path), sha=digest(path))
                if stage=='chapter' and label==data['mode'] and parsed:
                    trail.append((key,parsed))
                data['count']+=1
                if label in row['grades']:
                    marks = row['grades'][label]
                    if not row['facts'] or not re.fullmatch('[01]{%d}'%len(row['facts']),marks):
                        raise ValueError('Bad hand marks for '+key)
                    total=data['scores'].setdefault(stage,{}).setdefault(label,[0,0])
                    total[0]+=marks.count('1')
                    total[1]+=len(marks)
            if teacher and row['variants']:
                data['reviews']+=1
            data['pages'].append(row)
    if not target.exists():
        target.mkdir(parents=True)
    file=target/'Index.html'
    if file.exists() and not file.read_text('utf8').startswith('<!doctype html>\n<!-- '+VERSION+' -->'):
        raise FileExistsError(file)
    blob=json.dumps(data,ensure_ascii=False,allow_nan=False).replace('<',r'\u003c').replace('>',r'\u003e').replace('&',r'\u0026')
    html=Path(__file__).with_suffix('.html').read_text('utf8').replace('/*STUDY*/',blob)
    tmp=target/'.reading.tmp'
    with tmp.open('x',encoding='utf8') as f:
        f.write(html)
    tmp.replace(file)
    return data


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('work', type=Path)
    cli.add_argument('old', type=Path)
    cli.add_argument('dest', type=Path)
    a=cli.parse_args()
    d=assemble(local(ROOT/'Logs',a.work),local(ROOT/'Result',a.old),local(ROOT/'Result',a.dest))
    print(d['count'],d['reviews'],d['scores'])
