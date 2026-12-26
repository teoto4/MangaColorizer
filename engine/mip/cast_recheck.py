"""Second, conservative pass over hypotheses inside one chapter block."""
from contextlib import contextmanager, ExitStack
from io import BytesIO
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

from . import actor_memory, portrait_context as pc, portrait_judge
from .runtime import digest, fingerprint


VERSION = 'cast-recheck-1'
PAIR_LIMIT = 96
SINGLE = ('These are black-and-white portrait crops from the same manga. Are the main faces on the '
          'left and right depictions of the same recurring character or of two different characters? '
          'Compare bangs, hairline, eye shape, age and facial structure. Ignore expression, pose and '
          'changes of outfit or lighting. Answer exactly SAME, DIFFERENT or UNSURE.')
DOUBLE = ('Two columns of black-and-white drawings from the same manga. Each column shows one character, '
          'the top row being a close-up. Is the person in the left column the SAME character as in the '
          'right column, or DIFFERENT? Ignore rotation, expression, light and clothing changes. Focus on '
          'hairline, eyes, identity, facial structure and any distinguishing features. Give exactly one of '
          'SAME, DIFFERENT, UNSURE.')


def group(rows,indices):
    ids = [rows[i]['id'] for i in sorted(indices)]
    return dict(id='cast-'+fingerprint(ids)[:16],members=ids,status='hypothesis')


def plan(rows,clusters,cost):
    """Use only the original observations. Exclude conflicting group pairs first."""
    def rank(i):
        row = rows[i]
        x,_,r,_ = row['face']
        return -(row['face_score']+min(.21,.0007*(r-x))),i

    units = sorted(tuple(sorted(c,key=rank)) for c in clusters)
    items = []
    for a,b in combinations(range(len(units)),2):
        distances = cost[np.ix_(units[a],units[b])]
        high,low,mean = map(float,(distances.max(),distances.min(),distances.mean()))
        if high>=.90 or low>=.14 or mean>=.19 or not np.isfinite(mean):
            continue
        # Outlying views (occlusion, profile) should not determine which pair
        # gets priority when several links would contradict each other.
        items.append(dict(left=a,right=b,low=low,mean=mean,high=high,median=float(np.median(distances))))
    return units,sorted(items,key=lambda r:(r['median'],r['mean'],r['left'],r['right']))


def square(gray,box,margin,size):
    x,y,r,b = box
    if not (0<=x<r<=gray.width and 0<=y<b<=gray.height):
        raise ValueError('Некорректная рамка портрета')
    side = int(max(b-y,r-x)*(1+2*margin))
    x,y = int((x+r-side)*.5),int((y+b-side)*.5)
    padded = Image.new('L',(side,side),255)
    crop = gray.crop((max(x,0),max(y,0),min(x+side,gray.width),min(y+side,gray.height)))
    padded.paste(crop,(max(-x,0),max(-y,0)))
    return padded.resize((size,size),Image.Resampling.LANCZOS)


def views(files,rows,units,needed):
    """At most one decoded input page in memory. Never read a coloured result."""
    samples = {}
    selected = {i for n in needed for i in units[n][:2]}
    previous = None
    for i in sorted(selected):
        row = rows[i]
        path = files[row['offset']-1]
        if path!=previous:
            if digest(path)!=row['page']:
                raise ValueError('Изменился исходник при сверке')
            with Image.open(path) as source:
                gray = source.convert('L')
            previous = path
        samples[i] = (square(gray,row['head'],.085,294),square(gray,row['head'],.085,256),
                      square(gray,row['head'],.41,256))
    return samples


def panel(samples,left,right,second=False):
    """Reverse order on the second view and add a second crop to each column."""
    side = 256 if second else 294
    result = Image.new('RGB',(side*2+10,side*2+6 if second else side),(62,67,77))
    for j,unit in enumerate((right,left) if second else (left,right)):
        x = j*(side+10)
        result.paste(samples[unit[0]][int(second)],(x,0))
        if second:
            extra = samples[unit[1]][1] if len(unit)>1 else samples[unit[0]][2]
            result.paste(extra,(x,side+6))
    with BytesIO() as raw:
        result.save(raw,'PNG')
        return raw.getvalue()


def unite(rows,units,tests):
    """A missing, ambiguous or contradictory edge always prevents a merge."""
    links = set()
    for test in tests:
        if [r['answer'] for r in test['answers']]==['SAME','SAME']:
            links.add((test['left'],test['right']))
    remaining = [{i} for i in range(len(units))]
    for test in tests:
        x = remaining[test['left']]
        y = remaining[test['right']]
        if x==y or any((min(a,b),max(a,b)) not in links for a in x for b in y):
            continue
        both = x|y
        for i in both:
            remaining[i] = both
    output = []
    for i,neighbors in enumerate(remaining):
        if i!=min(neighbors):
            continue
        resolved = group(rows,[j for n in neighbors for j in units[n]])
        if len(neighbors)>1:
            resolved['parents'] = [group(rows,units[n])['id'] for n in sorted(neighbors)]
        output.append(resolved)
    return output


def evaluate(files,rows,features,scores,run,progress,stop):
    distance = pc.affinity([],features)
    labels = actor_memory.cluster(rows,features,distance,scores)
    cost = actor_memory.cost(rows,features,distance,scores) if len(labels)>1 else None
    units,proposals = plan(rows,labels,cost)
    tests = proposals[:PAIR_LIMIT]
    samples = views(files,rows,units,{t[k] for t in tests for k in ('left','right')})
    for i,row in enumerate(tests,1):
        if stop():
            raise InterruptedError('Сопоставление прервано')
        progress(i,len(tests),'Сверяю группы')
        a,b = units[row['left']],units[row['right']]
        first = run(panel(samples,a,b),SINGLE)
        row['answers'] = [first]
        if first['answer']=='SAME':
            row['answers'].append(run(panel(samples,a,b,True),DOUBLE))
    output = unite(rows,units,tests)
    record = dict(proposed=len(proposals),tested=len(tests),after=len(output),pairs=tests,
                  before=[dict(group(rows,u),views=[rows[i]['id'] for i in u[:2]]) for u in units])
    return output,record


@contextmanager
def scorer(root,files,data,progress,stop):
    """Lazily load the judge only if at least one pair passed pre-filtering."""
    proof = data['proof']['recheck'] = dict(version=VERSION,code=digest(Path(__file__)),
                                            inputs=fingerprint([SINGLE,DOUBLE]),limit=PAIR_LIMIT)
    data['comparisons'] = []
    with ExitStack() as context:
        check = None

        def run(image,question):
            nonlocal check
            if check is None:
                check,proof['runtime'] = context.enter_context(portrait_judge.worker(root,stop))
            return check(image,question)

        def score(rows,features,observations):
            groups,info = evaluate(files,rows,features,observations,run,progress,stop)
            data['comparisons'].append(info)
            return groups

        yield score
