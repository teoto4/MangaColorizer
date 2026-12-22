"""Deterministic tests of material boundaries, optional review and pixel guards."""
import sys
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
import surfaces as sf


def fixture():
    g=np.full((360,480),190,np.uint8)
    g[:,143]=12
    a=np.full((*g.shape,3),[236,183,149],np.uint8)
    alt=a.copy()
    # An artificial cool patch next to an identical sleeve across a one-pixel seam.
    a[116:188,71:221]=[159,165,191]
    a[g<=32]=12
    mask=g<=32
    mask[131:138,80:90]=True
    votes=np.zeros((*g.shape,6),'f')
    votes[:,:144,sf.SKIN]=5
    votes[:,144:,sf.CLOTH]=6
    mono=np.zeros((*g.shape,3),np.uint8)
    mono[:,:144,0]=2
    mono[:,144:,1]=2
    j=dict(boxes=[[[0,0,480,360]],[]],chapter=dict(approved=False,rects=[]))
    return g,a,mask,j,votes,mono,alt


def check(light=None,keep=False):
    g,a,mask,j,votes,mono,alt=fixture()
    if light:j['chapter']['frames']={'0':dict(light=light)}
    if keep:j['chapter']['guide']=dict(areas=[dict(kind='keep',rect=[60,80,150,210])])
    labels,info,hints=sf.regions(g,a,mask,j,votes,mono,alt,np.ones_like(g,'f'))
    assert labels[155,105]==sf.SKIN and labels[155,169]==sf.CLOTH
    out=sf.refine(g,a,mask,j,labels,votes,mono,hints,info,alt)
    if light or keep:
        assert np.array_equal(a,out)
        return
    assert info['patches']==1 and info['cast']>3500
    assert np.array_equal(out[mask],a[mask])
    assert np.array_equal(out[:,143:],a[:,143:])
    assert np.all(sf.lab(out)[145:172,88:129,1]>0)
    L=lambda x:cv2.cvtColor(x,cv2.COLOR_RGB2LAB)[:,:,0]
    assert cv2.absdiff(L(out),L(a)).max()<=3


def test_abstain():
    g,a,m,j,votes,mono,alt=fixture()
    assert sf.run(g,a,m,j,None,lambda:True) is a
    assert sf.observe(None,g,a,j,lambda:True) is None
    j['chapter']['approved']=True
    assert sf.run(g,a,m,j,None,lambda:False) is a
    # Foreground is not enough on its own. Reject confidently parsed objects.
    votes[:]=0
    votes[:,:,sf.OBJECT]=10
    mono[:]=0
    labels,info,hints=sf.regions(g,a,m,j,votes,mono,alt,np.ones_like(g,'f'))
    assert labels[155,105]==sf.OBJECT
    assert np.array_equal(a,sf.refine(g,a,m,j,labels,votes,mono,hints,info,alt))


def test_rotations():
    g,a,m,j,*_=fixture()
    g[:]=0
    g[18:25,2:7]=1
    with patch.object(sf.s,'segment',side_effect=lambda net,img:img if img.ndim==2 else np.zeros(img.shape[:2],np.uint8)):
        votes,mono=sf.observe(None,g,a,j,lambda:False)
    assert np.array_equal(mono[:,:,0]>0,g>0)
    assert votes[22,4,sf.SKIN]>3 and not votes[4,22,sf.SKIN]


if __name__=='__main__':
    check()
    check('night')
    check('sunset')
    check(keep=True)
    test_abstain()
    test_rotations()
    print('Surface checks passed')
