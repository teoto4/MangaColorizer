"""Offline checks for Fix hints. No model or user files required."""
from pathlib import Path
import tempfile
import sys
from unittest.mock import patch
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import repair
import tint


def invalid(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError('Expected rejected hint')


def check():
    assert tint.options({})['mode']=='auto'
    assert tint.options({'name':'Ткань'})['material']=='fabric'
    for hint in (None,{'name':'bad\nname'}, {'mode':'custom'}, {'mode':'sample','point':[1,1.3]},
                 {'mode':'color','color':'#fffxxx'}, {'name':'x'*65}):
        invalid(lambda: tint.options(hint))
    rgb=np.full((160,240,3),[119,176,112],np.uint8)
    rgb[40:105,138:209]=[191,111,203]
    rgb[80:82]=8
    rgb[44:52,138:209]=[118,69,125]
    g=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    sel=np.zeros_like(g,bool)
    sel[40:105,138:209]=True
    guard=(g<=32)
    for point in ([-1,45],[100,80],[165,65],[300,100]):
        invalid(lambda: tint.sample(rgb,guard|sel,point))
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp)/'Logs').mkdir()
        with patch.object(repair,'ROOT',Path(tmp)),patch.object(repair.paint,'layout',return_value=[[],[]]),\
             patch.object(repair.paint,'flux',side_effect=AssertionError('unexpected generation')):
            for hint in [dict(mode='sample',point=[28,52],name='Рукав'),
                         dict(mode='color',color='#77b070',name='Ткань')]:
                out,meta=repair.suggest(g,rgb,sel,[],{},guide_hint=hint)
                assert meta['changed']>4000
                assert np.array_equal(out[guard|~sel],rgb[guard|~sel])
                assert out[51,180,1]>out[51,180,0] and out[51,180,1]<out[54,180,1]
                assert out[40,138,1]>out[40,138,0]
                L=lambda a:cv2.cvtColor(a,cv2.COLOR_RGB2LAB)[:,:,0]
                assert cv2.absdiff(L(rgb),L(out)).max()<=3


if __name__=='__main__':
    check()
    print('Guided Fix tests passed')
