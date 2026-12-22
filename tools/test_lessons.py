"""Offline guards for saved examples and the two interview modes."""
from pathlib import Path
import tempfile
import sys
from unittest.mock import patch, Mock
import numpy as np
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import guide
import lessons
import surfaces
import object_mask as om
import pose
import cast_review
import storyboard
import direction


def fixture():
    g=np.full((256,256),171,np.uint8)
    g[:,110]=12
    a=np.full((256,256,3),[235,164,132],np.uint8)
    labels=np.ones_like(g)
    labels[:,111:]=3
    a[:,111:]=[122,144,188]
    a[g<=32]=12
    mask=g<=32
    job=dict(source='test/page01.jpg',source_hash='one',boxes=[[[0,0,256,256]],[]],
             chapter=dict(anchors=[0],rects=[[0,0,253,254]],frames={},approved=False))
    return g,a,labels,mask,job


def test_lesson(folder):
    g,rgb,labels,mask,job=fixture()
    target=labels==1
    before=rgb.copy()
    before[66:101,65:158]=[125,151,192]
    edited=before.copy()
    edited[target]=rgb[target]
    model=Mock()
    model.run.return_value=[np.array([[0,.05],[.05,0]])]
    with patch.object(lessons,'BANK',folder),patch.object(lessons.s,'identity_features',return_value=np.zeros((1,768),'f')),patch.object(lessons.s,'session',return_value=model):
        assert lessons.learn(job,g,before,before,'rejected',[(1,target)])==0
        assert lessons.learn(job,g,before,edited,'accepted',[(1,target)])==1
        assert not lessons.prior(job)
        job.update(source='test/page02.jpg',source_hash='two')
        apply=lambda:lessons.apply(g,before,mask,labels,job,lambda:False)
        result=apply()
        assert job['fix_memory']['applied']
        assert np.linalg.norm(lessons.lab(result)[80,80]-lessons.lab(edited)[80,80])<3
        assert np.array_equal(result[~target|mask],before[~target|mask])
        assert lessons.apply(g,rgb,mask,labels,job,lambda:False) is rgb
        job['chapter']['approved']=True
        assert apply() is before
        job['chapter']['approved']=False
        job['chapter']['frames']={0:dict(light='night')}
        assert apply() is before
        job['chapter']['frames']={}
        job['independent']=True
        assert apply() is before
        assert not lessons.learn(job,g,before,edited,'ignored',[(1,target)])
        job['independent']=False
        job['chapter']['guide']=dict(zones=[dict(rect=[0,0,120,255],light='night')])
        assert apply() is before
        job['chapter'].pop('guide')
        model.run.return_value=[np.array([[0,.28],[.28,0]])]
        assert apply() is before
        for path in ('test/page00.jpg','other/page02.jpg','test/another02.jpg'):
            job.update(source=path)
            assert not lessons.prior(job)


def test_anatomy():
    g,a,labels,mask,job=fixture()
    a[65:75,50:60]=[111,166,221]
    a[65:75,130:140]=a[65:75,50:60]
    out,n=surfaces.skin_islands(g,a,mask,labels,job)
    assert n==100
    assert np.array_equal(a[:,110:],out[:,110:])
    job['chapter']['frames'][0]=dict(light='night')
    assert surfaces.skin_islands(g,a,mask,labels,job)[1]==0
    assert om.kind('участок кожи')==1
    assert om.kind('рукав')==3
    assert om.kind('прядь волос')==2
    assert om.kind('кожаный ремень')!=1
    # A white patch should retain a visible hue even on white paper.
    a[65:75,50:60]=255
    point=np.zeros_like(g,bool)
    point[65:75,50:60]=True
    job['_labels']=labels
    out,m,meta=om.contextual(g,a,point,job['boxes'][0],job,dict(material='skin',mode='auto'),mask)
    assert np.ptp(out[70,55])>16 and np.array_equal(out[~point],a[~point])
    two=point.copy()
    two[90:100,68:78]=True
    a[90:100,68:78]=[115,161,218]
    out,used,_=om.contextual(g,a,two,job['boxes'][0],job,dict(material='skin',mode='auto'),mask)
    assert np.array_equal(used,two) and np.array_equal(out[~two],a[~two])
    assert np.any(out[90:100,68:78]!=a[90:100,68:78])


def test_pose():
    g,rgb,labels,mask,job=fixture()
    pts=np.zeros((17,3))
    pts[7]=[50,52,.65]
    pts[9]=[50,147,.67]
    point=np.zeros_like(g,bool)
    point[66:76,45:55]=True
    rgb[point]=255
    job['_labels']=labels
    def fix():
        return om.contextual(g,rgb,point,job['boxes'][0],job,dict(material='skin',mode='auto'),mask)
    with patch.object(pose,'skeleton',return_value=pts):
        assert fix()[2]['donor']=='limb'
        pts[9,2]=.12
        assert fix()[2]['donor']=='figure'
        job['chapter']['rects'].append([10,10,120,120])
        try:fix()
        except ValueError as exc:assert 'пересекаются' in str(exc)
        else:raise AssertionError('must not assume the smaller figure owns a crossing')

def test_context():
    g,rgb,labels,mask,job=fixture()
    g[128:,:6]=0
    page=dict(size=[256,256],name='a',sha='a',scene={},borders=cast_review.band(g),
              panels=[[0,0,256,128],[0,128,256,256]])
    data=dict(faces=[],pages=[page],distances=[],roster_version=1)
    form=storyboard.defaults(data)
    z=form['scenes'][0]
    z['zones']=[dict(rect=z['boundary'],light='night')]
    guide_page=direction.compile_plan(data,form)['a']
    state=dict(guide=guide_page)
    direction.frame_overrides(state,page['panels'])
    assert state['frames'][0]['light']=='unknown' and state['frames'][1]['light']=='night'
    assert 'Night' in direction.prompt(guide_page,1) and 'Night' not in direction.prompt(guide_page,0)
    out=direction.grade(g,rgb,mask,guide_page,state)
    assert np.array_equal(out[:128],rgb[:128]) and np.array_equal(out[mask],rgb[mask])
    assert np.any(out[150:]!=rgb[150:])
    z['zones'][0]['rect']=[0,0,500,500]
    try:direction.compile_plan(data,form)
    except ValueError:pass
    else:raise AssertionError('bad light zone')
    features=dict(valid=True,hair=44,solid=False)
    faces=[dict(page=i,panel=0,tag=['woman'],features=features) for i in [0,1,1,2]]
    faces[-1]['features']=dict(valid=False)
    clusters=cast_review.roster(dict(faces=faces,distances=np.full((4,4),.03)))
    assert clusters==[[0,1],[2]]

def test_locked_palette():
    g=np.full((160,160),150,np.uint8)
    a=np.full((160,160,3),[230,130,35],np.uint8)
    mask=np.zeros_like(g,bool)
    mask[:,75]=True
    labels=np.full_like(g,3)
    page=dict(scene=dict(light='night'),areas=[dict(kind='keep',rect=[65,65,90,90])],
              cast=[dict(face=[55,55,105,105],rect=[40,40,120,125],
                         card=dict(key='C1',hair='каштановые'))])
    state={}
    palette_mask=np.zeros_like(mask)
    with patch.object(direction.s,'segment',return_value=labels):
        fixed=direction.correct(g,a,mask,page,state,net=object(),palette_mask=palette_mask)
    assert state['guided_hair'][0]['changed']>0
    assert not palette_mask[65:90,65:90].any()
    final=direction.grade(g,fixed,mask,page,state,palette_mask)
    assert np.array_equal(final[mask],a[mask])
    assert np.array_equal(final[65:90,65:90],a[65:90,65:90])
    assert 0<direction.lab(fixed)[85,105,1]-direction.lab(final)[85,105,1]<8

def test_ownership():
    import ownership
    gray=np.full((180,220),155,np.uint8)
    rgb=np.repeat(gray[:,:,None],3,axis=2)
    gray[:,100:120]=170
    all_person=np.ones_like(gray,bool)
    faces=[[36,26,74,60],[154,26,192,60]]
    boxes=[[10,10,151,177],[81,10,216,177]]
    cast=[dict(face=f,rect=b,panel=0,card=dict(key=f'C{i}')) for i,(f,b) in enumerate(zip(faces,boxes))]
    def parsing(net,crop):
        labels=np.full(crop.shape[:2],1,np.uint8)
        labels[5:35,20:64]=3
        labels[-20:]=10
        return labels
    state=dict(rects=boxes,ownership_panels=[[0,0,220,180]])
    with patch.object(ownership.s,'segment',side_effect=parsing),\
         patch.object(ownership.om,'init',return_value=None),\
         patch.object(ownership,'instance_mask',return_value=all_person):
        rows=ownership.infer(gray,rgb,dict(cast=cast),state,None)
    candidates=[]
    for row in rows:
        r=row['rect']
        assert row['skin'].any() and row['textile'].any()
        assert not np.any(row['skin']&row['textile'])
        candidates.append(om.place(gray,row['skin']|row['textile']|row['hair'],r))
    assert not np.any(candidates[0]&candidates[1])
    region=np.zeros((80,80),bool)
    region[10:76,10:26]=True
    region[45:65,45:65]=True
    seed=np.zeros_like(region)
    seed[10:28,10:26]=True
    connected=ownership.attached(region,seed,5)
    assert connected[73,15] and not connected[50,50]

def test_explicit_white():
    import tint
    gray=np.tile(np.linspace(80,240,80).astype('uint8'),(80,1))
    rgb=np.dstack((gray//2,gray,gray))
    old=rgb.copy()
    request=np.zeros_like(gray,bool)
    request[15:65,15:65]=True
    protect=np.zeros_like(gray,bool)
    protect[:,35]=True
    request&=~protect
    for caption in ('Белая майка','Белые турсы','сделай майку белой'):
        hints=tint.options(dict(name=caption))
        assert hints['requested_color']=='#ffffff'
        result,mask,meta=om.contextual(gray,rgb,request,[[0,0,80,80]],
                                      {'_labels':np.full_like(gray,3)},hints,protect)
        assert meta['donor']=='color'
        assert np.array_equal(result[~request],old[~request])
        assert np.ptp(result[mask].astype('int16'),axis=1).max()<=3
        assert result[40,50].mean()>result[40,20].mean()+30
    assert 'requested_color' not in tint.options(dict(name='Белая майка',mode='sample',point=[1,1]))
    assert 'requested_color' not in tint.options(dict(name='Кожа'))

def test_garment_pieces():
    import garment
    shape=(150,220)
    anchor=np.zeros(shape,bool)
    anchor[30:95,40:90]=True
    allowed=anchor.copy()
    allowed[42:60,96:126]=True
    allowed[75:92,97:130]=True
    allowed[110:125,47:95]=True
    supported=anchor.copy()
    supported[42:60,96:126]=True
    selected=garment.collect_pieces(allowed,anchor,supported,allowed,supported)
    assert selected[50,110]       # the same garment, separated by an occluder
    assert selected[50,50]        # the garment under the click
    assert not selected[80,110]  # matching colour alone
    assert not selected[113,60]  # another item further away
    g=np.full(shape,146,np.uint8)
    color=np.full((*shape,3),[55,130,220],np.uint8)
    labels=np.full(shape,3,np.uint8)
    blocked=np.zeros(shape,bool)
    from tint import options
    hints={**options(dict(name='Белая майка')),'expand':True}
    with patch.object(om,'outline',return_value=(anchor,'parser')),\
         patch.object(garment,'selection',return_value=selected):
        fixed,used,meta=om.contextual(g,color,anchor,[[0,0,220,150]],{'_labels':labels},
                                    hints,blocked)
    assert meta['route']=='garment'
    assert np.array_equal(used,selected) and np.array_equal(fixed[~used],color[~used])

def test_modes(tmp):
    files=['hero01.jpg','beach15.png']
    assert guide.suggest_mode('.',files)=='single'
    assert guide.suggest_mode('Full manga',files)=='chapter'
    assert guide.suggest_mode('.',['p2.png','p3.jpg'])=='chapter'
    for f in files:(tmp/f).write_bytes(f.encode())
    session=guide.Session(tmp,tmp/'out',tmp/'cache')
    session.choose('.',files,'auto')
    def fake(files,*args):
        f=files[0]
        return dict(pages=[dict(name=f.name,sha=guide.storyboard.digest(f),scene={},size=[100,100],panels=[])],
                    faces=[],distances=[])
    with patch.object(guide.storyboard,'scan',fake):
        session.prepare()
        assert len(session.singles)==2
        session.active().answers['scenes'][0]['note']='green jacket'
        session.save(session.active().answers)
        session.current=1
        assert not session.active().answers['scenes'][0].get('note')
        plan=session.save(session.active().answers)
        assert len(plan)==2 and plan[0][session.files[0].name]['scene']['note']=='green jacket'
        with patch.object(guide.paint,'run',return_value=0) as run:
            session.process(plan)
            assert run.call_count==2
            assert all(x.kwargs['independent'] and len(x.kwargs['pages'])==1 for x in run.call_args_list)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as t:
        test_lesson(Path(t)/'learn')
        test_anatomy()
        test_pose()
        test_context()
        test_locked_palette()
        test_ownership()
        test_explicit_white()
        test_garment_pieces()
        test_modes(Path(t))
    print('Saved corrections, anatomy and interview checks passed')
