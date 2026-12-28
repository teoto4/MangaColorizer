"""Training-only colour axes and optional within-sampler feedback for repeated garments.

The controller changes a forecast in latent space. It never writes pixels to the
output, updates an identity, decides whether clothes exist or invokes a second model pass.
"""
from pathlib import Path
import math
import torch
from torch.nn import functional as F
from .runtime import digest
from .moss_author import require
from .moss_colour_head import SCALE

VERSION='moss-chroma-axes-1'


def directions(shift,observed,kernel=3):
    """Learn a small linear response using exact target vs grayscale training pairs."""
    require(kernel in (1,3,5) and observed.shape[1]==2 and shift.shape[1]==128 and
            shift.shape[0]>=3 and shift.shape[0]==observed.shape[0] and
            shift.shape[2:]==observed.shape[2:],'Incompatible calibration data')
    padded=F.pad(observed,(kernel//2,)*4,mode='replicate') if kernel>1 else observed
    x=F.unfold(padded,kernel).transpose(1,2).reshape(-1,kernel*kernel*2).double()
    y=shift.flatten(2).transpose(1,2).reshape(-1,128).double()
    fit=torch.linalg.solve(x.T@x+torch.eye(x.shape[1],device=x.device)*(.35*len(x)),x.T@y)
    axis=fit.float().T.reshape(128,2,kernel,kernel).contiguous()
    require(bool(torch.isfinite(axis).all()) and 0<float(axis.norm())<4,'Bad colour response')
    return axis


def response(field,axis):
    return F.conv2d(F.pad(field,(axis.shape[-1]//2,)*4,mode='replicate'),axis)


def restore(home,proof):
    from safetensors.torch import load_file
    file=home/'axes.safetensors'
    require(proof['schema']==VERSION and proof['file']==digest(file) and
            proof['code']==digest(Path(__file__)),'Changed colour axes')
    x=load_file(str(file),device='cpu')['axes']
    require(x.shape==(128,2,3,3) and torch.isfinite(x).all() and 0<float(x.norm())<4,
            'Invalid colour parameters')
    return x


def attention(pixels):
    """Require a cell-sized patch of material. Blocks near a true edge carry less weight."""
    require(pixels.ndim==2 and all(sz%16==0 for sz in pixels.shape),'Invalid steering grid')
    areas=F.avg_pool2d(pixels.float()[None,None],16,16)
    return ((areas-.23)/.61).clamp(0,1)


def correction(estimate,weight,goal):
    """Preserve shading. Correct most of the global bias and only small local deviations."""
    require(estimate.shape[:2]==(1,2) and estimate.shape[2:]==weight.shape[2:] and
            weight.shape[:2]==(1,1) and goal.shape==(1,2,1,1),'Wrong control shape')
    average=lambda area:(area*estimate).sum((2,3),keepdim=True)/area.sum().clamp(min=1)
    first=average(weight)
    # Downweight outliers (e.g. printed lettering). A robust centre is sufficient.
    spread=(estimate-first).norm(dim=1,keepdim=True)
    centre=average(weight*(10./spread.clamp(min=10)))
    requested=goal-centre
    residual=(centre-estimate).clamp(-12.,12.)
    vector=requested+.21*residual
    delta=vector*(18./vector.norm(dim=1,keepdim=True).clamp(min=18))
    return weight*delta,centre


class Regulator:
    """One sampler-local session. The region set is constant throughout the trajectory."""
    def __init__(self,model,axis,regions,strength):
        require(.0<strength<=1.5 and bool(regions),'Expected active reference regions')
        self.reader=model.eval().requires_grad_(False)
        self.axis=axis
        self.regions=[]
        self.strength=strength
        self.observations=[]
        total=0
        for mask,colour in regions:
            target=torch.tensor(colour,dtype=torch.float32).reshape(1,2,1,1)
            require(torch.isfinite(target).all() and target.norm()<40,'Invalid proposed hue')
            self.regions.append((attention(mask),target))
            total=total+mask.to(torch.int16)
        require(int(total.max())<=1,'Two palette owners for one pixel')

    def __call__(self,args):
        x=args['denoised']
        sigma=float(args['sigma'].flatten()[0])
        require(x.shape[:2]==(1,128) and self.regions[0][0].shape[2:]==x.shape[2:] and
                0<=sigma<=1.001 and math.isfinite(sigma),'Changed MOSS input')
        if sigma>.81 or sigma<.025:
            return x
        amount=min(1.,(.82-sigma)/.26)*min(1.,sigma/.09)*self.strength
        self.reader.to(x.device)
        estimate=self.reader(x.float())*SCALE
        vector=torch.zeros_like(estimate)
        weights=torch.zeros_like(estimate[:,:1])
        centres=[]
        for mask,goal in self.regions:
            mask=mask.to(x.device)
            delta,centre=correction(estimate,mask,goal.to(x.device))
            vector+=delta
            weights+=mask
            centres.append([round(float(v),3) for v in centre.flatten()])
        # A learned response may span neighbouring latent cells. Never modify a non-target cell.
        vector=vector/weights.clamp(min=1.)
        delta_z=response(vector,self.axis.to(x.device))*(weights>0)
        require(torch.isfinite(delta_z).all(),'Invalid latent adjustment')
        self.observations.append(dict(sigma=round(sigma,5),amount=round(amount,5),centres=centres))
        return x+delta_z.to(x)*amount
