"""No models, originals or external services required."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import sys
from unittest.mock import patch
import cv2
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))
import batch
import chapter
import direction as director
import guide
import materials
import paint
import review
import storyboard

def grouping():
    faces=[dict(page=i,panel=0,tag=['woman'],face=[0,0,20,20],rect=[0,0,30,40],view=[0,0,30,30])
           for i in [0,1,1,3]]
    data=dict(faces=faces,distances=[[0,.05,.058,.17],[.05,0,.03,.063],
        [.058,.03,0,.12],[.17,.063,.12,0]],pages=[dict(name=str(i),sha=str(i),scene={},size=[100,100],
        panels=[[0,0,100,100]]) for i in range(4)])
    groups=storyboard.groups(data)
    assert [0,1] in groups and [2] in groups and [3] in groups
    ans=storyboard.defaults(data)
    ans['chars'][0].update(name='Мать',hair='яркие тёмно-каштановые',eyes='слабо-фиолетовые')
    ans['outfits']={'0':'красный свитер'}
    ans['scenes'][1].update(light='daylight',frames={'0':'Silver pin'},cut=True)
    ans['scenes'][0]['areas']=[dict(kind='keep',rect=[10,20,50,45])]
    ans['extra']=[dict(page=3,face=[51,12,74,55],key='C1')]
    plan=director.compile_plan(data,ans)
    assert 'red sweater' in director.prompt(plan['0'])
    assert plan['0']['areas']==ans['scenes'][0]['areas']
    ans['scenes'][0]['areas'][0]['rect'][3]=105
    try:director.compile_plan(data,ans)
    except ValueError:pass
    else:raise AssertionError('Accepted out-of-bounds area')
    ans['scenes'][0]['areas'][0]['rect'][3]=45
    assert 'sweater' not in director.prompt(plan['1']) and 'chestnut' in director.prompt(plan['3'])
    assert 'violet' not in director.prompt(plan['3']) and director.swatch(plan['3']['cast'][-1]['card']['eyes'])[1]
    assert director.prompt(plan['1'],0).startswith('Silver pin')
    assert 'daylight' in director.prompt(plan['1']) and plan['1']['scene']['cut']
    assert director.face_key({'guide':plan['1']},[0,0,30,30]) is None
    ans['extra'][0]['face']=[0,0,111,12]
    try:director.compile_plan(data,ans)
    except ValueError:pass
    else:raise AssertionError('Accepted out-of-bounds face')
    sc=storyboard.analyze('indoor\n\ntatami\n\ndaylight\npresent\nwood, door\nA short event')
    assert sc['place']=='indoor' and sc['materials']==['door','wood']
    assert 'short event' not in director.prompt(plan['0'])
    assert storyboard.analyze('Place: outdoor\nLight: night')['light']=='night'

def eyes():
    g=np.full((140,180),255,np.uint8)
    rgb=np.full((*g.shape,3),255,np.uint8)
    labels=np.zeros_like(g)
    labels[32:57,60:95]=4
    labels[85:120,60:95]=5
    g[40:43,65:90]=110
    g[93:96,65:90]=110
    rgb[43:47,65:90]=[251,212,80]
    with patch.object(director.s,'segment',return_value=labels):
        zone=director.eye_region(g,rgb,(10,10,170,130),labels*0,labels*0,None)
    assert zone[41,79] and zone[44,79] and not zone[46,63]
    assert not zone[85:].any()
    with patch.object(director.s,'segment',side_effect=[labels,labels*0]):
        assert not director.eye_region(g,rgb,(10,10,170,130),labels,labels*0,None).any()

def material():
    assert not materials.agrees('exposed skin\npaper')
    assert not materials.agrees('clothed figure')
    assert materials.agrees('Exposed skin\nFace')
    assert list(materials.windows([[0,0,140,400],[130,4,270,400]]))==[([0,1],[0,0,270,400])]
    assert len(list(materials.windows([[0,0,140,400],[146,0,270,400]])))==2
    g=np.full((150,220),199,np.uint8)
    base=np.full((*g.shape,3),[126,159,216],np.uint8)
    warm=np.full_like(base,[224,167,134])
    mask=np.zeros_like(g,bool)
    mask[:,42]=True
    labels=np.zeros_like(g)
    labels[:,80:130]=10
    def resolve(label,alt):
        with patch.object(materials.s,'segment',return_value=labels),patch.object(
                materials,'classify',return_value=label):
            return materials.patches(g,base,[warm,alt],mask,None,Path('.'),{})
    assert np.array_equal(resolve('cloth',warm),base)
    assert np.array_equal(resolve('skin',base),base)
    a=resolve('skin',warm)
    assert np.array_equal(a[mask|(labels==10)],base[mask|(labels==10)]) and np.any(a!=base)
    light=lambda a:cv2.cvtColor(a,cv2.COLOR_RGB2LAB)[:,:,0]
    assert cv2.absdiff(light(base),light(a)).max()<=3
    state={'guide':{'areas':[dict(kind='skin',rect=[25,30,116,112]),
                             dict(kind='keep',rect=[76,32,115,93])]},'rects':[]}
    allowed=np.zeros_like(mask)
    allowed[30:112,25:116]=True
    allowed[32:93,76:115]=False
    allowed[mask]=False
    def run(score,alternatives):
        with tempfile.TemporaryDirectory(dir=ROOT/'Logs') as temp,patch.object(
                materials.reg,'align',side_effect=lambda g,a:(a,dict(selected=score))):
            return materials.resolve(g,base,mask,[],state,Path(temp),lambda *args:next(alternatives),
                                     lambda g,rgb,fast:rgb,42,0)
    assert np.array_equal(run(.48,iter([warm])),base)
    assert np.array_equal(run(.92,iter([base,base])),base)
    guided=run(.92,iter([warm,warm]))
    assert not any('error' in row for row in state['material_checks'])
    assert np.any(guided!=base) and np.array_equal(guided[~allowed],base[~allowed])
    assert cv2.absdiff(light(base),light(guided)).max()<=3

def stop_test(tmp):
    # Rehearse 35/72 including an existing PNG and an unrelated subfolder.
    src=tmp/'Input'
    for d in ['engine','Config','Logs','Input/sub','Result']:(tmp/d).mkdir(parents=True)
    (tmp/'artifacts.json').write_text('[]')
    cfg=dict(mode='chapter',format='PNG',seed=42,long_side=1152,save_intermediates=False,
             panel_context=False,detail_panels=0,spot_check=False,repeat_art=False,chapter_review=True)
    (tmp/'Config/settings.json').write_text(json.dumps(cfg))
    g=np.full((100,200),230,np.uint8)
    g[40:42]=0
    im=Image.fromarray(g)
    for k in range(1,73):im.save(src/f'p{k}.png')
    im.save(src/'sub/test.png')
    assert len(batch.inputs(src))==72 and len(batch.inputs(src,True))==73
    old=tmp/'Result/p1.png'
    old.write_bytes(b'old')
    renders=[]
    def render(*args):
        renders.append(1)
        if len(renders)==35:assert batch.request(tmp/'Logs')==1
        return np.stack((g,g,g),2)
    def blank(*args):return dict(rects=[],hits={},anchors=[],prompt='')
    status={}
    with patch.object(paint,'ROOT',tmp),patch.object(paint,'flux',render),patch.object(
        paint,'layout',return_value=[[],[]]),patch.object(chapter,'prepare',blank),patch.object(
        review,'inspect',side_effect=AssertionError('unexpected review')),contextlib.redirect_stdout(io.StringIO()):
        assert paint.run(src,tmp/'Result',progress=status.update)==0
    assert status['stopped'] and status['done']==35
    assert batch.request(tmp/'Logs')==0 and len(renders)==35
    jobs=[json.loads(path.read_text('utf8')) for path in (tmp/'Logs').glob('*/*/run.json')]
    assert old.read_bytes()==b'old' and len(jobs)==35
    assert {Path(j['source']).stem for j in jobs}=={f'p{k}' for k in range(1,36)}
    assert all(j['review_skipped']=='stop' and j['draft_hash']==review.digest(Path(j['output'])) for j in jobs)
    assert len(list((tmp/'Result').glob('*.png')))==36
    print('Stop simulation: 35 of 72, hashes match, no overwrite.')
    session=guide.Session(src,tmp/'Result',tmp/'cache')
    try:session.choose('.',['../bad.png'])
    except ValueError:pass
    else:raise AssertionError('Accepted unlisted source')
    session.choose('.',['p2.png','p1.png'])
    assert [p.name for p in session.files]==['p1.png','p2.png']
    def partial(*args,pages,guide,progress,independent):
        assert [p.name for p in pages]==['p2.png'] and 'p1.png' in guide and not independent
        progress(done=1,stopped=False)
        return 0
    with patch.object(guide,'ROOT',tmp),patch.object(paint,'run',partial):
        session.process({'p1.png':{},'p2.png':{}},1)
        assert '1 из 1' in session.status['message']
    pre=guide.signature(session.files)
    im.transpose(Image.Transpose.FLIP_TOP_BOTTOM).save(src/'p1.png')
    assert pre!=guide.signature(session.files)

def subset(tmp):
    source=tmp/'Input'/'Chapter'
    source.mkdir(parents=True)
    paths=[source/f'p{k}.png' for k in range(3)]
    for k,path in enumerate(paths):Image.new('L',(100,100),50*k).save(path)
    pages=[dict(name=p.name,sha=storyboard.digest(p),size=[100,100],
                panels=[[0,0,100,100]],scene={}) for p in paths]
    pages[2]['repeat']=0
    faces=[dict(page=k,panel=0,tag=['woman'],face=[0,0,20,20],
                rect=[0,0,30,40],view=[0,0,30,30]) for k in range(3)]
    scan=dict(pages=pages,faces=faces,distances=[[0,.2,.2],[.2,0,.2],[.2,.2,0]])
    form=dict(chars=[dict(key='C7',person='woman',hair='каштановые')],
              links=['C7','','C7'],scenes=[{}, {}, dict(place='mixed',reuse=True,
                zones=[dict(rect=[0,0,100,100],light='night')],frames={'0':'at night'})],
              extra=[dict(page=2,face=[40,30,75,60],key='C7')],outfits={'2':'белая рубашка'})
    s=guide.Session(source.parent,tmp/'Result',tmp/'cache')
    store=s.cache/guide.signature(paths)
    store.mkdir(parents=True)
    guide.write(store/'scan.json',scan)
    guide.write(store/'answers.json',form)
    s.choose('Chapter',['p2.png'],'chapter')
    s.prepare()
    assert s.data['faces'][0]['page']==0 and 'repeat' not in s.data['pages'][0]
    assert s.answers['links']==['C7'] and s.answers['outfits']=={'0':'белая рубашка'}
    assert s.answers['extra'][0]['page']==0
    with patch.object(s,'process') as process:
        s.automatic()
        plan,=process.call_args.args
        assert list(plan)==['p2.png'] and plan['p2.png']['cast'][0]['card']['key']=='C7'
        s.automatic(blank=True)
        process.assert_called_with(None,use_studio=False)
    s.save({**s.answers,'scenes':[{}]})
    s.prepare()
    assert s.answers['scenes']==[{}]
    assert json.loads((store/'answers.json').read_text('utf8'))==form
    s.choose('Chapter',[p.name for p in paths],'chapter')
    with patch.object(storyboard,'scan',return_value=dict(pages=pages,faces=[],distances=[])):
        s.prepare(force=True)
    assert not s.answers['links']
    s.prepare()
    assert s.data==scan and s.answers==form
    s.choose('Chapter',['p0.png'],'single')
    assert s.saved_selection() is None
    s.choose('Chapter',['p0.png','p1.png'],'single')
    assert all(child.saved_selection() is None for child in s.singles)
    Image.new('L',(100,100),200).save(paths[2])
    s.choose('Chapter',['p2.png'],'chapter')
    assert s.saved_selection() is None


def frame_context():
    panels=[[0,0,100,100],[0,110,100,210]]
    state={'guide':{'scene':{'place':'mixed','light':'night'},
                    'zones':[dict(rect=panels[1],light='daylight')]},
           'frames':{0:dict(place='outdoor',site='street',light='artificial'),
                     1:dict(place='indoor',site='room',light='unknown')}}
    director.frame_overrides(state,panels)
    assert state['frames'][0]['light']=='artificial'
    assert state['frames'][1]['place']=='indoor' and state['frames'][1]['light']=='daylight'
    state['guide']['scene']['place']='outdoor'
    director.frame_overrides(state,panels)
    assert state['frames'][1]['site']=='other'


def webp(root):
    base=root/'input'
    folder=base/'Series'
    folder.mkdir(parents=True)
    (base/'Study').mkdir()
    frame=Image.new('RGBA',(72,80),(61,56,145,0))
    frame.putpixel((15,18),(0,0,0,255))
    frame.save(folder/'10.WEBP',lossless=True)
    frame.save(base/'Study/ignore.webp',lossless=True)
    frame.save(folder/'moving.webp',save_all=True,append_images=[Image.new('RGB',(72,80),'red')],
               duration=200,loop=0,lossless=True)
    (folder/'broken.webp').write_bytes(b'partial')
    frame.save(folder/'2.png')
    assert [p.name for p in batch.inputs(base,True)]==['2.png']
    src=folder/'10.WEBP'
    before=src.read_bytes()
    session=guide.Session(base,root/'output',root/'sessions')
    assert session.groups=={'Series':['2.png','10.WEBP']},session.groups
    session.choose('Series',['10.WEBP'])
    assert session.files==[src]
    assert np.array_equal(paint.read(src),paint.read(folder/'2.png'))
    assert src.read_bytes()==before
    try:
        paint.read(folder/'moving.webp')
    except ValueError:
        pass
    else:
        raise AssertionError('Animated WebP opened as a page')


if __name__=='__main__':
    grouping()
    eyes()
    material()
    with tempfile.TemporaryDirectory(dir=ROOT/'Logs') as temp:
        stop_test(Path(temp))
        subset(Path(temp))
    with tempfile.TemporaryDirectory(dir=ROOT/'Logs') as temp:
        webp(Path(temp))
    frame_context()
    print('Guide checks passed.')
