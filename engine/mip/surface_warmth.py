"""Second opinion on large, cold-looking patches of skin.

Both drafts can be wrong. Start with a strong cluster of independent
material and colour cues. Relax the material threshold towards the edges
only on the same connected surface. Reject a correction that would end
in the middle of a flat, still disputed area. No target skin swatch.
"""
import cv2
import numpy as np

from . import moss_light, surface_tint

VERSION = 'surface-warmth-1'


def _lab(image):
    return cv2.cvtColor(image.astype('f')/255,cv2.COLOR_RGB2Lab)


def _small(arr,shape):
    return cv2.resize(arr,shape,interpolation=cv2.INTER_AREA)


def _nearest(arr,shape):
    return cv2.resize(arr,shape,interpolation=cv2.INTER_NEAREST)


def _ramp(x,start,width):
    return np.clip((x-start)/width,0.,1.)


def _blur(a,r):
    return cv2.GaussianBlur(a.astype('f'),(0,0),r,borderType=cv2.BORDER_REPLICATE)


def _average(a,r,mask=None):
    kernel = (r*2+1,)*2
    if mask is None:
        return cv2.boxFilter(a.astype('f'),-1,kernel)
    weight = mask.astype('f')
    total = cv2.boxFilter(a*weight[:,:,None],-1,kernel)
    return total/np.maximum(cv2.boxFilter(weight,-1,kernel),.0001)[:,:,None]


def _night(gray,panels,lights):
    veto = np.zeros_like(gray)
    blocked = {r['panel'] for r in lights if r.get('light')=='night'}
    for row in panels:
        if row['id'] in blocked:
            x,y,r,b = row['rect']
            veto[y:b,x:r] = 1
    return veto


class View:
    """CV operations use donor resolution. Final colour uses the original grid."""

    def __init__(self,gray,first,protected,panels,lights,materials,field,shape):
        if (gray.dtype!=np.uint8 or gray.ndim!=2 or first.shape!=gray.shape+(3,)
                or first.dtype!=np.uint8 or materials.shape!=gray.shape or protected.shape!=gray.shape
                or protected.dtype!=np.bool_ or field.ndim!=3 or field.shape[2]!=4
                or not np.isfinite(field).all() or len(shape)!=2 or not (32<=min(shape)<=max(shape)<=1152)):
            raise ValueError('Несовместимые данные для контрольного черновика')
        self.original = gray
        self.image = first
        self.protected = protected
        self.shape = shape
        self.night = _night(gray,panels,lights)
        self.mono = _small(gray,shape)
        self.covered = _small(protected.astype('f'),shape)
        self.material = _nearest(materials,shape)
        self.luma,self.red,self.yellow = cv2.split(_lab(_small(first,shape)))
        _,self.skin,self.hair,self.cloth = cv2.split(cv2.resize(field,shape))
        competition = np.maximum(self.hair,self.cloth)
        self.valid = (self.mono>=45)&(self.covered<.6)&(_nearest(self.night,shape)==0)
        self.candidate = self.valid&((self.material==1)|(self.material==0))
        cold = ((self.yellow < -3.5)&(self.red<24)&(self.red > -9)&
                (self.yellow > -31)&(self.luma>23))
        margin = ((self.skin>.25)&(competition<.22)&(self.skin-competition>.13)&
                  ((self.skin>.34)|(competition<.14)))
        self.domain = margin&self.candidate
        self.cold = cold&self.domain
        self.radius = max(3,round(shape[0]*.019))
        self.minimum = max(64,round(shape[0]*shape[1]*.0015))

    def preflight(self):
        # The second source can only remove seeds. A failed bound lets us
        # skip an entire model load without rejecting a possible repair.
        dense = self.cold&(_average(self.domain,self.radius)>.36)&(_average(self.cold,self.radius)>.20)
        count = int(dense.sum())
        return dict(version=VERSION,candidates=count,minimum=self.minimum,needed=count>=self.minimum)

    def regions(self,base,source):
        if base.shape!=self.image.shape or source.shape!=self.shape[::-1]+(3,) or source.dtype!=np.uint8:
            raise ValueError('Неверные размеры контрольного черновика')
        light,red,yellow = cv2.split(_lab(source))
        L,a,b = cv2.split(_lab(_small(base,self.shape)))
        classic = (b > -1.)&(a > -3.)&(a<40)&(b<40)&(L>30)
        warm = (red>=.4)&(yellow>=1.8)&(red<=40)&(yellow<=36)&(yellow<=1.6*red+8)&(light>29)
        usable = warm&(classic|((red>3)&(yellow>=3.5)))&self.domain
        seeds = usable&self.cold
        trusted = seeds&(_average(usable,self.radius)>.36)&(_average(seeds,self.radius)>.20)
        if int(trusted.sum())<self.minimum:
            return np.zeros_like(trusted),[]
        # Require a warm donor throughout, including in shadows. Do not
        # promote an unambiguous neighbouring item of clothing or hair.
        weak = (red>-.3)&(yellow>1.3)&(red<52)&(yellow<41)&(yellow<1.6*red+9)&(light>24)
        plausible = ((self.yellow<2)&(self.red<32)&(self.red > -11)&
                     (self.yellow > -32)&(self.luma>15))
        compatible = (self.skin>.03)&(self.hair<.49)&(self.cloth<.49)
        zone = weak&self.candidate&plausible&compatible
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
        bridge = cv2.morphologyEx((zone|trusted).astype('uint8'),cv2.MORPH_CLOSE,kernel)
        bridge[_nearest(self.night,self.shape)>0] = 0
        n,index = cv2.connectedComponents(bridge,connectivity=8)
        support = np.bincount(index[trusted],minlength=n)
        area = np.bincount(index[zone],minlength=n)
        count = np.bincount(index[seeds],minlength=n)
        selected = (support>=self.minimum)&(count>=.13*area)
        selected[0] = False
        keep = selected[index]&(zone|trusted)
        if not keep.any():
            return keep,[]
        return self._screen(keep,trusted,light,red,yellow,kernel)

    def _screen(self,kept,core,L,a,b,kernel):
        # Distance to a region boundary and the nearest inside colour at
        # the same point. An edge through similar pixels in *both* drafts
        # suggests a partial fix and a conspicuous seam.
        bridge = cv2.morphologyEx(kept.astype('uint8'),cv2.MORPH_CLOSE,kernel)
        n,index = cv2.connectedComponents(bridge,connectivity=8)
        relevant = np.bincount(index[core&kept],minlength=n)
        if np.count_nonzero(relevant)>32:
            raise ValueError('Слишком много раздельных областей')
        interior = (L>=19)&(self.mono>44)&(self.luma>12)&(self.covered<.2)
        paper = (self.mono>=234)&(a<=1.)&(b<=2.4)
        possible = (a>0)&(b>.3)&(b<41)&(b<1.6*a+9)&(self.yellow<4)&(self.luma>13)&interior&~paper
        cues = np.stack([self.mono*.076,self.luma*.29,L*.28,a*.80,b*.88,
                         self.red*.94,self.yellow*.99],axis=2).astype('f')
        accepted = np.zeros(n,bool)
        reports = []
        for i in np.flatnonzero(relevant):
            area = index==i
            sel = area&kept
            start = sel&core
            dist,ix = cv2.distanceTransformWithLabels((~area).astype('uint8'),cv2.DIST_L2,5,
                                                        labelType=cv2.DIST_LABEL_PIXEL)
            ring = (dist>1)&(dist<=self.shape[0]*.018)&~kept
            outside = ring&possible
            table = np.zeros((ix[area].max()+1,cues.shape[2]),'f')
            table[ix[area]] = cues[area]
            gap = np.linalg.norm(cues[outside]-table[ix[outside]],axis=1)
            open_count = int((gap<12).sum())
            total = int(sel.sum())
            coverage = int(start.sum())/total
            cold = float((self.yellow[sel]<-6.).mean())
            competitor = float(np.maximum(self.hair,self.cloth)[start].mean())
            score = float(self.skin[start].mean())
            outer = open_count/max(1,int(ring.sum()))
            edge = open_count/total
            from_b = float(np.median(self.yellow[start]))
            to_b = float(np.median(b[start]))
            veto = []
            if cold<.30 or coverage<.25:
                veto.append('isolated')
            if outer>.35 or edge>.17:
                veto.append('flat-cut')
            if competitor>.18 or score<.30:
                veto.append('material')
            if from_b > -6 or to_b<4:
                veto.append('weak')
            accepted[i] = not veto
            reports.append(dict(area=total,seeds=int(start.sum()),coverage=coverage,cold=cold,
                                competitor=competitor,skin=score,open=outer,edge=edge,
                                source_b=from_b,donor_b=to_b,veto=veto))
        return kept&accepted[index],reports


    def _tint(self,source,region):
        """Transport local chroma, never a fixed RGB value or donor shading."""
        L,a,b = cv2.split(_lab(source))
        span = max(2,self.shape[0]/840*5)
        coarse = region.astype('f')
        near = _average(coarse,round(.032*self.shape[0]))
        far = _average(coarse,round(.067*self.shape[0]))
        fine = _blur(coarse,2.*.62*span)
        home = _ramp(near,.008,.36)
        line = _ramp(fine,.024,.48)
        mid = _ramp(far,.05,.22)
        reach = np.maximum(line,np.maximum(_ramp(near,.08,.54)*.98,
                            _ramp(far,.17,.56)*_ramp(self.skin,.02,.22)*.95))
        # A white highlight can interrupt a single surface. Use it only
        # where other cues surround it. Isolated white areas stay untouched.
        red = _ramp(b,.15,3.8)*_ramp(a,-.4,2.4)*_ramp(1.7*a+10-b,0.,4.)
        pearl = _ramp(L,87,9)*_ramp(b,-1.,2.)*_ramp(fine,.4,.32)
        weak = np.maximum(np.maximum(red,pearl),_ramp(fine,.66,.28))
        cool = _average((b<.4)&(a<2.)&(L<84),max(2,round(span*.8)))
        shield = _ramp(.43-cool,0,.26)
        fence = _ramp(.67-self.hair,0,.19)*_ramp(.65-self.cloth,0,.20)
        shade = _ramp(self.skin,-.08,.27)*fence
        gain = np.maximum(weak*line,home*mid*red)*.8+reach*weak*.2
        gain *= np.maximum(shade,line)
        gain *= np.maximum(_ramp(self.yellow,-32,10)*_ramp(-self.yellow,-5,9),
                           _ramp(mid,.4,.55)*red*_ramp(-self.yellow,-8,13))
        gain *= np.maximum(shield,_ramp(a,4.,7.)*_ramp(b,2.,5.))
        neutral = (self.material==1)|(self.material==0)
        gain *= np.maximum(neutral.astype('f'),_ramp(self.skin,.25,.24)*fence*line)
        gain *= _ramp(self.luma,7.,22.)
        gain = (1-.28)*_blur(gain,2.)+.28*_blur(gain,span*2.*1.35)
        edge = np.maximum(shield,np.maximum(_ramp(fine,.46,.39),_ramp(a,4.,7.)*_ramp(b,2.,5.)))
        gain *= _ramp(weak+.38*line,.0,.68)*np.clip(edge*1.5,0,1)*fence
        gain[_nearest(self.night,self.shape)>0] = 0

        solid = (a>3.)&(b>3.5)&(a<38)&(b<32.)&(L>37.)&region
        chroma = source.astype('f')-moss_light.luma(source)[:,:,None]
        radius = max(4,round(.043*self.shape[0]))
        pool = _average(chroma,radius,solid)
        fraction = _average(solid,radius)
        shadow = _average(chroma,round(.026*self.shape[0]),region)
        mix = _ramp(fraction,.012,.09)[:,:,None]
        pool = pool*mix+shadow*(1-mix)
        pool *= np.minimum(1.,27./np.maximum(1.,np.linalg.norm(pool,axis=2)))[:,:,None]
        target = (1-.55)*chroma+.55*pool
        limit = 36.-10.*_ramp(55-self.luma,0.,30)
        target *= np.minimum(1.,limit/np.maximum(np.linalg.norm(target,axis=2),1.))[:,:,None]
        return _blur(target,.62),gain

    def apply(self,base,source):
        extent,records = self.regions(base,source)
        report = dict(self.preflight(),regions=records,changed=0,accepted=sum(not s['veto'] for s in records))
        if not extent.any():
            return self.image,report
        target,gain = self._tint(source,extent)
        output = self.image.copy()
        lum = moss_light.luma(output)
        original_size = self.original.shape[::-1]
        weight = cv2.resize(gain,original_size)
        weight *= _ramp(lum.astype('f'),10,48)*_ramp(255.-lum,0,14)
        weight *= _ramp(self.original.astype('f'),31,29)
        chosen = (weight>.009)&~self.protected&(self.night==0)
        previous = output[chosen].astype('f')-lum[chosen,None]
        delta = cv2.resize(target,original_size)[chosen]-previous
        delta *= np.minimum(64./np.maximum(1.,np.linalg.norm(delta,axis=1)),1.)[:,None]
        surface_tint.transport(output,lum,chosen,delta*weight[chosen,None])
        changed = np.max(cv2.absdiff(output,self.image),axis=2)>1
        output[~changed] = self.image[~changed]
        if (not np.array_equal(moss_light.luma(output),lum) or
                np.any(changed&(self.protected|(self.night>0)))):
            raise ValueError('Нарушена защита освещения, оригинальных линий или яркости')
        report['changed'] = int(changed.sum())
        return output,report
