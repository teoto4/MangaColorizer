"""Fast local regression checks without model weights, user input or network access."""
from pathlib import Path
import sys
import tempfile
import json
from unittest.mock import patch
import cv2
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))
import paint
import registration

def test_mask():
    # A speech balloon and an unrelated patch behind floating text.
    g=np.full((320,340),181,np.uint8)
    g[:12]=255
    g[40:105,70:145]=255
    g[60:90,80:85]=21
    g[150:200,124:129]=35
    mask=registration.protect_text(g,[[],[(75,45,144,99),(95,145,145,205)]])
    assert np.all(mask[:12]) and np.all(mask[40:105,70:145])
    assert mask[161,126] and not mask[160,105] and not mask[120,90]

def test_alignment():
    rng=np.random.default_rng(42)
    g=np.full((320,256),238,np.uint8)
    for x,y in rng.integers(10,240,(50,2)):
        cv2.circle(g,(int(x),int(y)),9,12,2)
    src=g.copy()
    rgb=np.repeat(g[...,None],3,axis=2)
    same,meta=registration.align(g,rgb)
    assert not meta['aligned'] and np.array_equal(same,rgb)
    raw=np.roll(rgb,4,axis=0)
    _,meta=registration.align(g,raw)
    assert meta['aligned'] and meta['selected']>meta['raw']+.25
    assert np.array_equal(g,src)

def test_retries(tmp):
    # Simulate poor output, then a good retry and a failed retry.
    source=tmp/'in'
    result=tmp/'out'
    source.mkdir()
    (tmp/'Logs').mkdir()
    (tmp/'Config').mkdir()
    (tmp/'engine').mkdir()
    (tmp/'artifacts.json').write_text('[]')
    g=np.full((192,128),228,np.uint8)
    g[::10,:]=13
    Image.fromarray(g).save(source/'sample.png')
    cfg=dict(mode='balanced',long_side=1152,seed=42,format='PNG',save_intermediates=False)
    for i,mode in enumerate(('balanced','balanced','classic')):
        cfg['mode']=mode
        (tmp/'Config/settings.json').write_text(json.dumps(cfg))
        calls=[]
        def fake(gray,folder,palette,side,seed):
            calls.append(side)
            if len(calls)==1 and mode=='balanced':
                return np.full((*gray.shape,3),200,np.uint8)
            if i==1:raise OSError('retry unavailable')
            return np.repeat(gray[...,None],3,axis=2)
        with patch.object(paint,'ROOT',tmp),patch.object(paint,'flux',fake),patch.object(paint,'layout',return_value=[[],[]]),patch.object(paint.time,'strftime',return_value=str(i)):
            assert paint.run(source,result)==0
        record=next((tmp/'Logs').glob(str(i)+'-*/1/run.json'))
        data=json.loads(record.read_text(encoding='utf8'))
        assert calls==([1152] if i==2 else [1152,1024])
        assert data['ink_errors']==0 and data['used_side']==(1024 if i==0 else 1152)
        if i==1:assert data['review_suggested'] and 'retry_error' in data
    assert len(list(result.glob('*.png')))==3

if __name__=='__main__':
    test_mask()
    test_alignment()
    with tempfile.TemporaryDirectory(dir=ROOT/'Logs') as temp:
        test_retries(Path(temp))
    print('Checks passed.')
