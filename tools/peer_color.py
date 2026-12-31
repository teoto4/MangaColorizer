"""Bind a missed accessory to an independently checked patch on an adjacent page."""
import re
import json
from PIL import Image
import numpy as np

import book_pairs as bp
import book_context as context
import manga_ai as ai
from mip.cloth_book import child, ensure
from mip.runtime import fingerprint
from mip import fix_patch as fx, quality_patch

VERSION = 'reading-peer/3'


def agrees(sample, expected):
    """Compare pigment direction separately from exposure on a neighbouring page."""
    error=np.linalg.norm(sample-expected)
    if error<=50:
        return True
    a,b=sample-sample.mean(),expected-expected.mean()
    ca,cb=np.linalg.norm(a),np.linalg.norm(b)
    return bool(error<=88 and min(ca,cb)>=45 and .5<=ca/cb<=1.5
                and abs(float(sample.mean()-expected.mean()))<=40 and a@b >= .94*ca*cb)


def eligible(note):
    return (note['certainty']=='high' and note['issue'] in {'missed','wrong_tone','material'}
            and note['kind'] in {'clothing','object','metal','hair'}
            and not note['sample_2d'] and re.fullmatch(r'#[0-9a-fA-F]{6}',note['color'])
            and note['panel']>0 and context.key(note['owner']) not in {'','unknown'}
            and note['part'].strip() and note['evidence'].strip())


def instance(o):
    return context.key(o['owner']),context.key(o['part'])


def match(item,peers,note):
    """No recolouring by adjacency alone. Require a traceable identity in this very panel."""
    ensure(eligible(note),'Нет подходящего образца.')
    owner,part=instance(note)
    same=[o for o in item['context']['observations'] if o['panel']==note['panel']
          and context.key(o['owner'])==owner]
    location=''
    if owner=='scene':
        # A recurrent prop needs an explicit identity in both frames and
        # an evidenced place. "Scene" on its own is never an owner.
        same=[o for o in same if instance(o)==(owner,part)]
        ensure(len(same)==1 and same[0]['kind']=='prop' and same[0]['state'] in ('visible','partial')
               and same[0]['evidence'].strip() and note['kind'] in {'metal','object'},
               'Неоднозначный предмет обстановки.')
        location=context.key(context.place(same[0]))
        ensure(location,'Не установлено место действия.')
    timelines={o.get('timeline','') for o in same}
    ensure(len(timelines)==1 and '' not in timelines,'Не определён владелец в этом кадре.')
    types={'clothing':{'garment'},'object':{'prop'},'metal':{'garment','prop'},'hair':{'body'}}
    matches=[]
    for p in peers:
        ensure(p['scan']['book']==item['scan']['book'] and p.get('edition')==item.get('edition')
               and abs(p['scan']['position']-item['scan']['position'])==1,'Чужой лист.')
        for o in p['context'].get('observations',[]):
            if (instance(o)!=(owner,part) or o.get('timeline') not in timelines
                    or o['kind'] not in types[note['kind']] or not o['evidence'].strip()
                    or o['state'] not in ('visible','partial','worn','pulled_aside')):
                continue
            if note['kind']=='hair' and 'hair' not in part.split():
                continue
            if location and (context.key(context.place(o))!=location or o['kind']!='prop'):
                continue
            matches.append((p,o))
    known=[o for o in same if instance(o)==(owner,part)]
    ensure(matches and len(known)<=1 and len({(o['kind'],context.key(o['tone'])) for o in
            [m[1] for m in matches]+known})==1,'Нет однозначного соседнего образца.')
    p,o=matches[0]
    # No attempt to prove that a garment is back solely because a neighbour wore it.
    if o['kind']=='garment':
        ensure(known and known[0]['state']==o['state'],'Состояние одежды не подтверждено здесь.')
    return p,o


def read(provider,cache,data,images):
    contract='inspect_peer'
    request=fingerprint(dict(version='reading-peer/1',provider=provider,task=ai.contract(contract),data=data,
                             images=[(im.size,bp.sha(im.tobytes())) for im in images]))
    file=child(cache,request+'.json')
    if file.exists():
        doc=json.loads(file.read_bytes())
        reply=doc['reply']
        ensure(doc['key']==request and doc['digest']==fingerprint(reply),'Изменился ответ сравнения.')
    else:
        try:
            reply=ai.ask(provider,contract,data,images)
        except ai.AnalysisRefused:
            reply=dict(status='refused')
        bp.exclusive(file,bp.serialize(dict(key=request,reply=reply,digest=fingerprint(reply))))
    if reply.get('status')=='refused':
        raise ai.AnalysisRefused('Проверка предмета не выполнена.')
    ai.validate(reply,ai.SCHEMAS[contract])
    ensure(reply['status']=='ok' and reply['match']=='same' and reply['light']=='compatible'
           and reply['reason'].strip(),'Нельзя подтвердить предмет и освещение.')
    return dict(reply,request=request)


def compare(item,peers,note,gray,load,provider,cache):
    peer,o=match(item,peers,note)
    _,(l,t,r,b)=fx.anchors(note,gray.shape)
    pad=max(52,round(max(b-t,r-l)*.55))
    crop=gray[max(0,t-pad):b+pad,max(0,l-pad):r+pad]
    other,rgb,guard,locked=load(peer)
    info=dict(owner=note['owner'],part=note['part'],point_2d=note['point_2d'],
              bbox_2d=note['bbox_2d'],context=item['context']['synopsis'][:320],
              adjacent=dict(panel=o['panel'],description=o['at'],detail=o['evidence'][:200]))
    images=[Image.fromarray(p) for p in (gray,crop,other,rgb['Original'])]
    reply=read(provider,cache,info,images)
    pos=reply['point_2d']
    ensure(len(pos)==2 and all(type(v) is int and 0<=v<=1000 for v in pos),'Неверная точка соседа.')
    x,y=[min(d-1,round(v*d/1000)) for d,v in zip(other.shape[::-1],pos)]
    # The independent answer was grounded on Original. Require the same colour in the raw view too.
    samples=[quality_patch._sample(rgb[v],x,y,guard|locked,3) for v in bp.VIEWS]
    ensure(np.linalg.norm(samples[0]-samples[1])<=44,'В двух версиях соседа разные образцы.')
    expected=np.float32(list(bytes.fromhex(note['color'][1:])))
    ensure(all(agrees(s,expected) for s in samples),'Образец не совпадает с палитрой.')
    return dict(reply=reply,source=fingerprint(peer),number=peer['scan']['position']+1,
                measured=quality_patch._hex(samples[0]),point=[x,y],part=o['part'],tone=o['tone'],
                panel=o['panel'],owner=o['owner'])
