"""A matched-latent palette loss and equal page exposure for small, single-work author studies."""
from collections import defaultdict
import math
import random

import torch
from torch.nn import functional as F
from .moss_author import require
from .moss_colour_head import SCALE

VERSION='moss-page-gamut-1'


def rounds(study,records,steps,seed):
    """Visit each unique training page exactly once per cycle, without replacement.

    Each pair of cycles sees one monochrome view and one weakly conditioned
    view per page. The two remain distinct crops. Validation never enters the draw.
    """
    sources=[r['sha256'] for r in study['split']['train']]
    by_page=defaultdict(lambda:{False:[],True:[]})
    require(len(sources)==len(set(sources)) and len(sources)>=3,'Need distinct source pages')
    seen=set()
    for i,_ in records:
        pair=study['pairs'][i]
        source=pair['source']['sha256']
        require(i not in seen and pair['group']=='train' and type(pair['cue'])==bool and
                pair['source'] in study['split']['train'],'Invalid sampled page')
        by_page[source][pair['cue']].append(i)
        seen.add(i)
    require(set(by_page)==set(sources) and 0<steps<=len(records),'Unequal training coverage')
    rng=random.Random(seed)
    n=len(sources)
    cycles=math.ceil(steps/n)
    rng.shuffle(sources)
    for buckets in by_page.values():
        for indexes in buckets.values():
            require(len(indexes)>=math.ceil(cycles/2),'Not enough different monochrome and guided examples')
            rng.shuffle(indexes)
    result=[]
    initial=[bool(j%2) for j in range(n)]
    # Rotate high and low noise between visits. A hard example does not always
    # occur at the same time or with the same conditioning.
    strata=list(range(n))
    rng.shuffle(strata)
    for k in range(cycles):
        values=[]
        for j,key in enumerate(sources):
            cue=initial[j]^(k%2==1)
            i=by_page[key][cue].pop()
            q=((strata[j]+round(n*.38)*k)%n+rng.random())/n
            # Mild bias towards the beginning of reverse diffusion.
            sigma=min(.993,.16+.84*q**.68)
            values.append(dict(index=i,cue=cue,round=k+1,sigma=round(sigma,7)))
        rng.shuffle(values)
        result.extend(values)
    return result[:steps]


def labels(tone):
    """Seven hue sectors, three neutrality classes, all in target coordinates only."""
    a,b=tone.unbind(1)
    c=(a*a+b*b).sqrt()*SCALE
    phase=torch.atan2(b,a)
    sector=((phase*(7./(2*math.pi))+.5).floor().long()%7)+2
    return torch.where(c<3.,0,torch.where(c<6.5,1,sector))


@torch.no_grad()
def attach(decoder,banks):
    """Stop-gradient calibration on each crop's existing colour latent, never on a test image."""
    device=next(decoder.parameters()).device
    for group,rows in banks.items():
        require(group in ('train','validation'),'No test images for loss or calibration')
        for _,data in rows:
            expected=data['chroma'].to(device)
            z=data['pair'][1:2].float().to(device)
            actual=decoder(z)
            require(actual.shape==expected.shape and actual.shape[1]==2 and
                    torch.isfinite(actual).all() and torch.isfinite(expected).all(),'Invalid palette head')
            bins=labels(expected)
            classes=F.one_hot(bins,num_classes=9).float().movedim(3,1)
            counts=classes.sum((2,3),keepdim=True)
            freq=counts/(z.shape[-2]*z.shape[-1])
            # Bound minority reweighting. Ignore isolated fragments for the regional statistic.
            gain=(.14/freq.clamp(min=.02)).sqrt().clamp(.65,1.9)
            scale=(classes*gain).sum(1,keepdim=True)
            error=actual-expected
            data['swatch']=dict(expected=(expected+.80*error.clamp(-.26,.26)).cpu().contiguous(),
                                average=(classes/(counts.clamp(min=1))*(counts>=14)).cpu().contiguous(),
                                weight=(scale/scale.mean()).cpu().contiguous())


def distance(x):
    return torch.sqrt(x.square().sum(dim=1,keepdim=True)+.0121)-.11


def forecast(prediction,record,w):
    """Pointwise colour, average colour in like regions and local chroma contrast."""
    reference=record['expected'].to(prediction)
    reference_areas=record['average'].to(prediction)
    weight=w*record['weight'].to(prediction)
    weight=weight/weight.mean().clamp(min=.02)
    error=prediction-reference
    area_error=torch.bmm(error.flatten(2),reference_areas.flatten(2).transpose(1,2))
    valid=reference_areas.sum((2,3))>.5
    regional=distance(area_error).sum()/valid.sum().clamp(min=1)
    # Force the correct change between two neighbouring materials or tones rather than
    # rewarding reduction in the difference between adjacent colours.
    def variation(dim):
        predicted=torch.diff(prediction,dim=dim)
        needed=torch.diff(reference,dim=dim)
        risk=(.35+needed.norm(dim=1,keepdim=True)).clamp(max=1.5)
        return (risk*distance(predicted-needed)).mean()
    contour=(variation(2)+variation(3))*.5
    magnitude=distance(prediction.norm(dim=1,keepdim=True)-reference.norm(dim=1,keepdim=True))
    colour=distance(error)
    direct=((.80*colour+.20*magnitude)*weight).mean()
    return .58*direct+.24*regional+.18*contour


def penalty(decoder,guided,x,t,data,weight):
    clean=x.float()-t.view(-1,1,1,1)*guided.float()
    predicted=decoder(clean)
    return forecast(predicted,data['swatch'],weight)
