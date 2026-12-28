"""Reversible per-page palette adjustment inside the local sampler. Studio only."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from studio_anima import torch,Image,np,comfy
from mip.runtime import local,digest
from mip import moss_colour_steer as steer,moss_colour_head as ch
from mip.moss_author import require
from moss_author_render import checked,read

VERSION='moss-sampler-chroma-1'


class Palette:
    def __init__(self,home,head,axes,strength):
        profile=local(home,head)
        directions=local(home,axes)
        meta=read(directions/'proof.json')
        require(.0<strength<=1.5 and meta['decoder']['sha256']==digest(profile/'head.json'),
                'Different controller model')
        self.reader=ch.restore(profile,read(profile/'head.json'),digest(home/'cache/cache.json'))
        self.axis=steer.restore(directions,meta)
        self.strength=strength
        self.key=dict(version=VERSION,driver=digest(Path(__file__)),head=digest(profile/'head.json'),
                      axes=digest(directions/'proof.json'),rate=strength)

    def index(self,path,items):
        with Image.open(path) as pic:
            require(pic.mode=='L','Invalid material map')
            mask=np.asarray(pic)
        h,w=mask.shape
        groups=[]
        for row in items:
            k=row['key']
            observed=mask==k
            require(0<k<=254 and observed.sum()==row['pixels'],'Unverified material support')
            observed=np.pad(observed,((0,-h%16),(0,-w%16)))
            pixels=torch.from_numpy(observed)
            if int((steer.attention(pixels)>.5).sum())>=7:
                groups.append((pixels,row['ab']))
        return steer.Regulator(self.reader,self.axis,groups,self.strength) if groups else None

    def garment(self,home,i,seal):
        folder=local(home,Path(str(i)))
        src=folder/'regions.json'
        data=read(src)
        require(data['spec']==digest(home/'setup.json') and data['input']==seal and data['index']==i,
                'Wrong garment constraints')
        track=self.index(checked(data['regions'],folder),data['targets'])
        require(track is not None,'No measured garment. Reuse an unregulated result instead')
        return track,digest(src)

    def appearance(self,scan,path,items):
        from mip.moss_colour_regions import constraints
        with Image.open(scan) as src,Image.open(path) as pic:
            require(src.mode==pic.mode=='L','Invalid material support')
            rows=constraints(np.asarray(src),np.asarray(pic),items)
        regions=[]
        for mask,meta in rows:
            h,w=mask.shape
            ready=np.pad(mask,((0,-h%16),(0,-w%16)))
            regions.append((torch.from_numpy(ready),meta['ab']))
        feedback=steer.Regulator(self.reader,self.axis,regions,self.strength) if regions else None
        return feedback,[entry for _,entry in rows]


@contextmanager
def sampling(controller):
    """Attach the forecasting function to a private clone. Never accumulate callbacks."""
    if controller is None:
        yield
        return
    original=comfy.sample.sample
    def run(model,*args,**kwargs):
        ephemeral=model.clone()
        require(not ephemeral.model_options.get('sampler_post_cfg_function'),'Existing forecast callback')
        ephemeral.set_model_sampler_post_cfg_function(controller)
        return original(ephemeral,*args,**kwargs)
    with patch.object(comfy.sample,'sample',run):
        yield
    require(len(controller.observations)>=2,'Inactive forecast controller')
