"""Group detected lines using the paper inside a bubble, direction and distance."""
from collections import Counter
import re
import unicodedata

import cv2
import numpy as np

from .translation_scan import HAN, LATIN, KANA, script, union


def area(rect):
    x,y,r,b = rect
    return (r-x)*(b-y)


def intersect(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))


def normalized(s):
    return ''.join(c for c in unicodedata.normalize("NFKC",s).casefold() if c.isalnum())


def paper(rgb):
    """Labels preserve the sign of the background. Zero is untrusted artwork."""
    labels = np.zeros(rgb.shape[:2], np.int32)
    for sign,mask in ((1,rgb.min(2)>227),(-1,rgb.max(2)<31)):
        n, ids, stats, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'), connectivity=4)
        ids[stats[:,4][ids] < max(100,int(mask.size*.0001))] = 0
        labels[mask] = sign*ids[mask]
    return labels


def background(labels,box):
    x,y,r,b = box
    region = labels[y:b,x:r]
    ind,c = np.unique(region[region!=0],return_counts=True)
    if not len(c):
        return 0
    i = np.argmax(c)
    if c[i] < .6*region.size:
        pad = max(3,round(min(r-x,b-y)*.3))
        band = labels[max(0,y-pad):b+pad,max(0,x-pad):r+pad]
        around,counts = np.unique(band[band!=0],return_counts=True)
        if len(around) and counts.max() > .33 * band.size:
            return int(around[np.argmax(counts)])
    return int(ind[i]) if c[i] > .21*region.size else 0


def choose_lines(scan, labels):
    cjk = sum(len(HAN.findall(t['text'])) for t in scan['lines'] if t['conf']>.76)
    latin = sum(len(LATIN.findall(t['text'])) for t in scan['lines'] if t['conf']>.76)
    english = latin > 3*cjk and latin>8
    possible = []
    for t in scan['lines']:
        txt = t['text']
        q = t['conf']
        if english and t['quality'] > q+.06 and len(t['en']) and not t['vertical']:
            txt,q = t['en'],t['quality']
        if not txt or q < .45 or (q<.75 and t['score']<.35):
            continue
        x,y,r,b = t['box']
        p = background(labels,t['box'])
        merit = .54*q + .31*t['score'] + .15*min(1,len(txt)/8)
        possible.append(dict(box=t['box'],text=txt,confidence=q,score=t['score'],paper=p,
                             vertical=t['vertical'],merit=merit))
    rows = []
    for t in sorted(possible,key=lambda a:-a['merit']):
        a = t['box']
        if any(intersect(a,b['box']) > .52*min(area(a),area(b['box'])) for b in rows):
            continue
        rows.append(t)
    return rows


def adjacent(a,b):
    if a['vertical'] != b['vertical']:
        return False
    same = a['paper'] and a['paper']==b['paper']
    if a['paper']*b['paper'] < 0:
        return False
    x,y,r,d = a['box']
    l,t,u,v = b['box']
    if a['vertical']:
        x,y,r,d = y,x,d,r
        l,t,u,v = t,l,v,u
    line = max(d-y,v-t)
    gap = max(y,t)-min(d,v)
    if min(d-y,v-t) < .43*line or gap < -.47*line or gap > (1.38 if same else .74)*line:
        return False
    if min(r,u)-max(x,l)<.33*min(r-x,u-l):
        return False
    return min(abs(x-l),abs(r-u),abs(x+r-l-u)*.5)<(2.5 if same else 1.06)*line


def join_text(rows,lang):
    text = ""
    for row in rows:
        part = row["text"]
        if lang == "en" and text:
            if text.endswith("-") and part[:1].isalpha():
                text = text[:-1]
            elif part[:1] not in '.,!?…':
                text += " "
        text += part
    return text


def dialogue_language(lines):
    """Distinguish dialogue from untranslated kana sound effects in a localized comic."""
    strong = [item["text"] for item in lines if item['confidence'] > .78]
    vote = script(''.join(strong))
    if vote != 'ja':
        return vote
    # Retain grammatical kana within prose, even where the page has large Chinese titles.
    prose = [v for v in strong if len(normalized(v)) >= 4 and HAN.search(v)]
    text = ''.join(prose)
    if script(text) != "zh":
        return vote
    if any(re.search("[ぁ-ゖ]{2,}", v) for v in strong if len(normalized(v)) >= 5):
        return vote
    # Require additional language evidence if only one short line survives.
    if len(HAN.findall(text)) < 12 and not re.search("[吗这们说谢点没请给让开岁会为来呢呀啊的]", text):
        return vote
    return 'zh'


def grouped(scan,rgb):
    labels = paper(rgb)
    lines = choose_lines(scan,labels)
    lang = dialogue_language(lines)
    if lang in ('zh','ja') and sum(int(i["vertical"]) for i in lines) < .23*len(lines):
        lines = [i for i in lines if not i["vertical"] or len(i["text"])>4]
    items = []
    remain = list(range(len(lines)))
    while remain:
        cluster = [remain.pop()]
        for i in cluster:
            add = [j for j in remain if adjacent(lines[i], lines[j])]
            cluster.extend(add)
            remain = [j for j in remain if j not in add]
        members = [lines[i] for i in cluster]
        vertical = members[0]['vertical']
        members.sort(key=lambda t:-t['box'][0] if vertical else t['box'][1])
        box = union(members)
        word = join_text(members,lang)
        part = Counter(t['paper'] for t in members).most_common(1)[0][0]
        if len(normalized(word))<1 and not part:
            continue
        items.append(dict(box=box,text=word,paper=part,vertical=vertical,
                          confidence=round(sum(t['confidence'] for t in members)/len(members),3),
                          lines=[dict(box=t['box'],text=t['text']) for t in members]))
    return items,lang
