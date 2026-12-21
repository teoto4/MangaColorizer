"""Local chapter smoke tests. Supply an original page and the matching PNG from a run."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))
import chapter
import paint
import repair
import registration

def test_pin(folder,original,output):
    # The test writes to its own folder and cannot modify the user's anchors.
    name=original.name
    for sub in ['input','engine','Config','Logs/anchors']:
        (folder/sub).mkdir(parents=True)
    (folder/'input'/name).write_bytes(original.read_bytes())
    (folder/'artifacts.json').write_text('[]')
    cfg=dict(mode='chapter',long_side=1152,seed=42,format='PNG',save_intermediates=False)
    (folder/'Config/settings.json').write_text(json.dumps(cfg))
    key=hashlib.sha256(original.read_bytes()).hexdigest()
    pin=folder/'Logs/anchors'/(key+'.png')
    pin.write_bytes(output.read_bytes())
    g=paint.read(original)
    expected=np.array(Image.open(pin).convert('RGB'))
    mask=registration.protect_text(g,paint.layout(g))
    expected[mask]=g[mask,None]
    with patch.object(paint,'ROOT',folder),patch.object(paint,'flux',side_effect=AssertionError('unexpected render')):
        assert paint.run(folder/'input',folder/'out')==0
    job=json.loads(next((folder/'Logs').glob('20*/*/run.json')).read_text('utf8'))
    assert job['chapter']['approved'] and 'chapter_error' not in job
    assert np.array_equal(expected,np.asarray(Image.open(job['output'])))

def test_repair(original,output):
    g=paint.read(original)
    rgb=np.array(Image.open(output).convert('RGB'))
    mask=np.zeros_like(g,bool)
    h,w=g.shape
    mask[h//4:h//2,w//4:w//2]=True
    def stub(gray,*args):
        return np.stack([gray,gray,np.clip(gray.astype(float)*.95,0,255)],axis=2).astype('uint8')
    with patch.object(repair.semantic,'vision',return_value='Object: cloth\nColor: blue'),patch.object(paint,'flux',stub):
        result,meta=repair.suggest(g,rgb,mask,[],{'config':{'save_intermediates':False}})
        assert meta['changed'] and np.array_equal(result[~mask],rgb[~mask])
        assert np.array_equal(result[g<=32],rgb[g<=32])

if __name__=='__main__':
    source,image=map(Path,sys.argv[1:3])
    with tempfile.TemporaryDirectory(dir=ROOT/'Logs') as temp:
        folder=Path(temp)
        test_pin(folder,source,image)
        with patch.object(repair,'ROOT',folder):test_repair(source,image)
    print('Chapter checks passed.')
