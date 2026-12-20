"""Run from the project root. Only public fixtures copied into Logs/bench are read."""
import sys,os,time,shutil,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'engine'))
import paint as p
from layout import layout
from PIL import Image
os.chdir(root)
bench=root/'Logs'/('repeat-'+str(time.time_ns()))
bench.mkdir()
for name in ['page.png','bw.jpg']:
    shutil.copy(root/'Logs/bench'/name,bench/name)
    d=bench/(name+'.vision')
    d.mkdir()
    (bench/(name+'.v2.txt')).write_text(p.plan(p.read(bench/name),d),encoding='utf8')
from PIL import Image
for i,f in enumerate(['page.png','bw.jpg']):
 base=bench.resolve()
 g=p.read(base/f)
 for tag,palette,side in [('vl',(base/(f+'.v2.txt')).read_text(encoding='utf8').strip(),1152),('large','',1536),('base','',1152)]:
    d=base/f'{tag}{i}';d.mkdir(exist_ok=True)
    rgb=p.flux(g,d,palette,side)
    Image.fromarray(p.merge(g,rgb,False)).save(base/f'{tag}{i}.png')
    if tag=='large':
        a,m,metrics=p.finish(g,rgb,layout(g))
        Image.fromarray(a).save(base/f'best{i}.png')
        (base/f'metrics{i}.json').write_text(json.dumps(metrics))
from layout import layout
import numpy as np
from PIL import Image
for i,f in enumerate(['page.png','bw.jpg']):
 base=bench.resolve()
 g=p.read(base/f)
 a=np.repeat(g[:,:,None],3,2)
 for j,(l,t,r,b) in enumerate(layout(g)[0]):
    d=base/f'panel{i}_{j}';d.mkdir(exist_ok=True)
    crop=g[t:b,l:r]
    rgb=p.flux(crop,d)
    a[t:b,l:r]=p.merge(crop,rgb,False)
 Image.fromarray(a).save(base/f'panels{i}.png')
import onnxruntime as rt,numpy as np,cv2
from PIL import Image
s=rt.InferenceSession('models/foreground.onnx',providers=['CPUExecutionProvider'])
for i,f in enumerate(['page.png','bw.jpg']):
 base=bench
 g=p.read(base/f)
 w=round(1024*g.shape[1]/len(g))
 a=np.zeros((1024,1024),'f')
 x=(1024-w)//2
 a[:,x:x+w]=cv2.resize(g,(w,1024))/255
 m=s.run(None,{s.get_inputs()[0].name:np.tile(a,(1,3,1,1))})[0][0,0,:,x:x+w]
 print(m.min(),m.max())
 Image.fromarray((m*255).astype('uint8')).save(base/f'mask{i}.png')
