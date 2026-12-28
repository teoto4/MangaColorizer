"""Audit material consistency on blind scan coordinates. Never transfer colour into a render."""
from pathlib import Path
from itertools import combinations
import argparse
import sys
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from mip.runtime import local,digest
from moss_author_set import checked,read,write
from moss_author_scores import verified,require


def colour(rgb):
    return '#'+''.join(f'{v:02x}' for v in np.rint(rgb).astype('uint8'))


def region(image,centres):
    values=[]
    for x,y in centres:
        require(12<=x<image.shape[1]-12 and 12<=y<image.shape[0]-12)
        values.append(np.median(image[y-12:y+13,x-12:x+13],axis=(0,1)))
    require(len(values)>=3 and len(values)==len(set(map(tuple,centres))))
    samples=np.stack(values)
    lab=cv2.cvtColor(samples[None].astype('f')/255,cv2.COLOR_RGB2LAB)[0]
    centre=np.median(lab,axis=0)
    return dict(samples=[colour(p) for p in samples],colour=colour(np.median(samples,axis=0)),
                lab=[round(float(v),3) for v in centre],
                spread=round(float(np.median(np.linalg.norm(lab[:,1:]-centre[1:],axis=-1))),3))


def dispersion(records):
    require(len(records)>1)
    dist=[round(float(np.linalg.norm(np.array(a['lab'][1:])-np.array(b['lab'][1:]))),2)
          for a,b in combinations(records,2)]
    return dict(regions=records,dist=dist,mean=round(sum(dist)/len(dist),2))


def font(size,bold=False):
    return ImageFont.truetype('C:/Windows/Fonts/'+('segoeuib.ttf' if bold else 'segoeui.ttf'),size)


def compare(job,guide,renderers,destination):
    rows=read(job/'set.json')['selection']
    markers=read(guide)
    points=markers['targets']
    require(2<=len(points)<=5 and 1<=len(renderers)<=3)
    require(len(set(renderers))==len(renderers) and not set(renderers).intersection({'raw','scan'}))
    require(all(type(r['page']) is int and 0<=r['page']<len(rows) for r in points))
    require(len({rows[r['page']]['book'] for r in points})==1)
    require(len({r['page'] for r in points})==len(points))
    width,height=160+330*(2+len(renderers)),147+228*len(points)
    board=Image.new('RGB',(width,height),(18,19,24))
    d=ImageDraw.Draw(board)
    d.text((24,12),markers['title'],font=font(25,True),fill='#f3f4fc')
    d.text((width-20,19),'Одни и те же координаты во всех версиях',font=font(17),fill='#afc4ce',anchor='rt')
    result={'markers':digest(guide),'observations':{}}
    options=[('scan','Скан'),('raw','MOSS RAW')]+[(name,markers['labels'][name]) for name in renderers]
    for j,(k,title) in enumerate(options):
        records=[]
        for i,t in enumerate(points):
            index=t['page']
            row=rows[index]
            require(t['title']==row['name'])
            if j<2:
                path=checked(row[k],ROOT/'Logs')
            else:
                folder=local(job/'render',Path(k))
                spec=read(folder/'setup.json')
                require(spec['data']==digest(job/'set.json') and spec['group']=='pages')
                path,_=verified(folder,index,row['scan'])
            with Image.open(path) as saved:
                image=saved.convert('RGB')
            require(list(image.size)==row['size'])
            rec=region(np.asarray(image),t['centers'])
            records.append(rec)
            if k=='scan':
                draw=ImageDraw.Draw(image)
                for x,y in t['centers']:
                    draw.ellipse((x-12,y-12,x+12,y+12),outline='#128388',width=3)
            x,y,r,b=t['crop']
            require(0<=x<r<=image.width and 0<=y<b<=image.height)
            require(all(x+12<=a<r-12 and y+12<=v<b-12 for a,v in t['centers']))
            box=image.crop((x,y,r,b))
            box.thumbnail((277,209),Image.Resampling.LANCZOS)
            left,top=151+j*330,103+i*228
            board.paste(box,(left,top))
            d.rounded_rectangle((left+281,top,left+310,top+box.height-1),radius=4,fill=rec['colour'])
            if j==0:
                d.text((24,top+72),'Стр. '+row['name'],font=font(21,True),fill='#e8e8ed')
        values=dispersion(records)
        label=title if j==0 else f"{title}  ·  Δab {values['mean']:.2f}"
        d.text((151+j*330,68),label,font=font(18,True),fill='#accfc0' if j>=2 else '#c6cbd4')
        result['observations'][k]=values
        print(k,[r['colour'] for r in records],values['dist'],values['mean'])
    d.text((24,height-44),'Цвет полоски — медиана по отмеченным участкам. Δab — среднее расстояние между страницами без L*. Меньше означает стабильнее.',
           font=font(15),fill='#c0c5d0')
    with destination.with_suffix('.png').open('xb') as f:
        board.save(f,format='PNG')
    write(destination.with_suffix('.json'),result)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('guide',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('versions',nargs='+')
    opts=cli.parse_args()
    base=local(ROOT/'Logs',opts.job)
    compare(base,local(base,opts.guide),opts.versions,local(base,opts.output))
