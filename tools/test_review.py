"""Reproducible tests without models, network calls or manga files."""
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
import chapter
import paint
import review

def test_consensus():
    def page(ab,place='indoor',track=1):
        row=dict(ab=ab,figure=0,panel=0,part='hair',light='artificial',place=place,track=track,pixels=2000)
        return dict(parts=[row])
    batch=[page([10,4]),page([8,2]),page([9,3]),page([-16,20]),page([2,4],'outdoor'),page([1,0],track=2)]
    batch.append(dict(page([20,1]),scene=dict(place='outdoor',light='day')))
    review.palette(batch)
    rows=[p['parts'][0] for p in batch]
    assert rows[3]['target']==[9,3] and rows[3]['support']==3
    assert all('target' not in row for row in rows[4:])
    assert rows[6]['scene_conflict']

def test_patches(root):
    rgb=np.full((64,64,3),[100,130,148],np.uint8)
    alt=rgb.copy()
    alt[:]=[160,105,117]
    alpha=np.zeros((64,64),np.uint8)
    alpha[4:40,12:62]=255
    mask=np.zeros_like(alpha,bool)
    mask[:,33]=True
    folder=root/'src'/'baseline'
    folder.mkdir(parents=True)
    ref=folder/'1.png'
    matte=folder/'1.mask.png'
    Image.fromarray(alt).save(ref)
    Image.fromarray(alpha).save(matte)
    item=dict(rect=[0,0,64,64],sha256=review.digest(ref),mask_sha256=review.digest(matte))
    (folder/'1.json').write_text(json.dumps(item))
    def run(key):
        return review.verified_patches(rgb,mask,root,dict(source_hash='src',draft_hash=key))
    assert not run('different')[1]
    result,changes=run('baseline')
    assert changes[0]['changed']>0
    outside=(alpha==0)|mask
    assert np.array_equal(result[outside],rgb[outside])
    brightness=lambda a:cv2.cvtColor(a,cv2.COLOR_RGB2LAB)[:,:,0]
    assert cv2.absdiff(brightness(result),brightness(rgb)).max()<=3

def test_run(root):
    for sub in ('engine','Config','Logs','in','out'):(root/sub).mkdir()
    config=dict(mode='chapter',format='PNG',seed=42,long_side=1152,save_intermediates=False,
                panel_context=False,detail_panels=0,spot_check=False,repeat_art=False,chapter_review=True)
    (root/'Config/settings.json').write_text(json.dumps(config))
    (root/'artifacts.json').write_text('[]')
    g=np.full((256,256),201,np.uint8)
    g[40:80]=0
    for name in ['a1','a2']:Image.fromarray(g).save(root/f'in/{name}.png')
    old=root/'out/a1.png'
    old.write_bytes(b'keep')
    def blank(*args):return dict(rects=[],hits={},anchors=[],prompt='')
    def render(*args):return cv2.cvtColor(g,cv2.COLOR_GRAY2RGB)
    with patch.object(paint,'ROOT',root),patch.object(paint,'flux',render),patch.object(
        paint,'layout',return_value=[[],[]]),patch.object(chapter,'prepare',blank),patch.object(
        review.s,'session',return_value=None),patch.object(review.s,'vision',return_value='P1 | indoor | day | continuation | walking'):
        assert paint.run(root/'in',root/'out')==0
    assert old.read_bytes()==b'keep'
    jobs=list((root/'Logs').glob('*/*/run.json'))
    assert len(jobs)==2
    for record in jobs:
        job=json.loads(record.read_text('utf8'))
        assert 'review' in job and job['review']['changed']==0
        assert job['draft_hash']==job['output_hash']
        assert np.all(np.asarray(Image.open(job['output']))[g==0]==0)

if __name__=='__main__':
    test_consensus()
    with tempfile.TemporaryDirectory(dir=ROOT/'Logs') as temp:
        test_patches(Path(temp))
        test_run(Path(temp))
    print('Review checks passed.')
