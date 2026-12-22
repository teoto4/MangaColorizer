"""Local colour transfer from a user-selected material. Never copy geometry."""
import re
import cv2
import numpy as np
from materials import bounded
from review import lab, unit

NAMES = {'кожа':'skin', 'лицо':'face', 'рука':'hand', 'волосы':'hair', 'глаза':'eyes',
         'ткань':'fabric', 'одежда':'clothing', 'плащ':'cloak', 'рукав':'sleeve',
         'рубашка':'shirt', 'майка':'tank top', 'футболка':'shirt',
         'трусы':'underwear', 'турсы':'underwear', 'брюки':'trousers',
         'металл':'metal', 'доспехи':'armor', 'меч':'sword',
         'дерево':'wood', 'камень':'stone', 'небо':'sky', 'вода':'water',
         'трава':'grass', 'кожаный ремень':'leather belt', 'фон':'background'}

COLOR_WORDS=(
    (r'бел(?:ый|ая|ое|ые|ой|ыми)|white','#ffffff'),
    (r'ч[её]рн(?:ый|ая|ое|ые|ой|ыми)|black','#232329'),
    (r'красн(?:ый|ая|ое|ые|ой|ыми)|red','#ba3439'),
    (r'син(?:ий|яя|ее|ие|ей|ими)|blue','#3e65a4'),
    (r'голуб(?:ой|ая|ое|ые|ыми)|light blue','#73b0dc'),
    (r'зел[её]н(?:ый|ая|ое|ые|ой|ыми)|green','#547b4d'),
    (r'сер(?:ый|ая|ое|ые|ой|ыми)|grey|gray','#89898b'),
)
OBJECT_FORMS={'майку':'майка','футболку':'футболка','рубашку':'рубашка','кожу':'кожа'}


def named_color(text):
    """Recognize one explicit colour before a known material or garment."""
    text=re.sub(r'^сделай\s+','',text.lower())
    for pattern,code in COLOR_WORDS:
        match=re.fullmatch(r'(?:'+pattern+r')\s+(.+)',text)
        if not match:match=re.fullmatch(r'(.+?)\s+(?:'+pattern+r')',text)
        if not match:continue
        noun=OBJECT_FORMS.get(match[1],match[1])
        if noun in NAMES:return NAMES[noun],code
        if noun in NAMES.values():return noun,code
    return None


def options(raw):
    if not isinstance(raw,dict):
        raise ValueError('Проверьте подсказку.')
    name=raw.get('name','')
    if not isinstance(name,str) or not re.fullmatch(r"[\w .,'ёЁ()\-]{0,64}",name):
        raise ValueError('Название до 64 знаков. Используйте буквы, цифры и пробелы.')
    name=name.strip()
    hint=dict(name=name,material=NAMES.get(name.lower(),name),mode=raw.get('mode','auto'))
    if hint['mode']=='sample':
        point=raw.get('point')
        if not isinstance(point,list) or len(point)!=2 or not all(type(v) is int for v in point):
            raise ValueError('Укажите такой же предмет на странице.')
        hint['point']=point
    elif hint['mode']=='color':
        color=raw.get('color')
        if not isinstance(color,str) or not re.fullmatch('#[0-9a-fA-F]{6}',color):
            raise ValueError('Выберите оттенок.')
        hint['color']=color
    elif hint['mode']!='auto':
        raise ValueError('Выберите источник цвета.')
    else:
        explicit=named_color(name)
        if explicit:hint.update(material=explicit[0],requested_color=explicit[1])
    return hint


def sample(rgb,excluded,point):
    x,y=point
    h,w=excluded.shape
    if not (0<=x<w and 0<=y<h) or excluded[y,x]:
        raise ValueError('Укажите образец за пределами выделения, вдали от текста и линий.')
    # Limit support to the connected neighbourhood of the click. Reject
    # ink, sharp colour changes and highlights instead of averaging a square.
    r=max(10,min(52,round(min(h,w)*.025)))
    l,t=max(0,x-r),max(0,y-r)
    sl=np.s_[t:y+r+1,l:x+r+1]
    x,y=x-l,y-t
    image=rgb[sl]
    L=cv2.cvtColor(image,cv2.COLOR_RGB2LAB)[:,:,0].astype('f')
    ab=lab(image)
    if L[y,x]<42 or L[y,x]>247:
        raise ValueError('Нажмите в полутоне образца, вдали от блика или густой тени.')
    valid=(~excluded[sl])&(L>35)&(L<251)&(np.abs(L-L[y,x])<85)&(unit(ab-ab[y,x])<23)
    _,cc=cv2.connectedComponents(valid.astype('uint8'),connectivity=4)
    patch=valid&(cc==cc[y,x])
    if patch.sum()<12:
        raise ValueError('Однородный участок слишком мал. Укажите точку чуть дальше от края.')
    base=np.median(ab[patch],axis=0)
    # A lit edge and a shadow can have different hue, even on one material.
    tones=L[patch]
    if np.ptp(tones)<16 or patch.sum()<40:
        return base,np.zeros(2,'f'),int(patch.sum())
    low,high=np.percentile(tones,[28,72])
    dark=np.median(ab[patch&(L<=low)],axis=0)
    light=np.median(ab[patch&(L>=high)],axis=0)
    return base,np.clip(light-dark,-14,14),int(patch.sum())


def transfer(rgb,mask,protected,guide):
    if not mask.any():raise ValueError('Выделите фрагмент для правки.')
    if guide['mode']=='sample':
        base,slope,count=sample(rgb,protected|mask,guide['point'])
    else:
        color=np.array(list(bytes.fromhex(guide['color'][1:])),np.uint8)
        base=lab(color.reshape(1,1,3))[0,0]
        slope=np.zeros(2,'f')
        count=0
    x,y,w,h=cv2.boundingRect(mask.astype('uint8'))
    rect=np.s_[y:y+h,x:x+w]
    current=rgb[rect]
    inside=mask[rect]&~protected[rect]
    if not inside.any():raise ValueError('Здесь только защищённые линии или текст.')
    L=cv2.cvtColor(current,cv2.COLOR_RGB2LAB)[:,:,0].astype('f')
    L0=np.median(L[inside])
    material=guide['material'].lower()
    specular=material in ('metal','sword','armor','glass','water')
    # Preserve the target's actual lighting. A reference supplies chroma and
    # a small relative shift between shadows and highlights, never brightness.
    window=np.clip((L-L0)/90,-.65,.65)
    goal=base+slope*window[:,:,None]
    white=245 if not specular else 222
    scale=np.clip((255-L)/(255-white),.12,1)*np.clip((L-15)/65,.08,1)
    if material in ('skin','face','hand'):
        goal[:,:,0]+=np.clip(-window*4,-2,3)
    goal*=scale[:,:,None]
    # A feather over a contrasting stain leaves a coloured ring. Repair
    # those pixels fully, tapering only where the old hue already fits.
    d=cv2.distanceTransform(np.pad(inside.astype('uint8'),1),cv2.DIST_L2,3)[1:-1,1:-1]
    mismatch=np.clip(unit(lab(current)-goal)/18,0,1)
    alpha=np.maximum(np.clip(d/2.5,.4,1),mismatch)*inside
    out=rgb.copy()
    out[rect]=bounded(current,~inside,alpha,goal)
    return out,dict(sample_pixels=count,ab=base.tolist(),slope=slope.tolist())
