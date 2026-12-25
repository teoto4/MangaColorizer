import numpy as np, cv2, onnxruntime as rt
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def layout(g, *, session=None):
    h,w=g.shape
    scale=1024/max(w,h)
    a=cv2.resize(g,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
    y,x=[(1024-v)//2 for v in a.shape]
    canvas=np.full((1024,1024),114,np.uint8)
    canvas[y:y+a.shape[0],x:x+a.shape[1]]=a
    s=session if session is not None else rt.InferenceSession(str(ROOT/'models/panels.onnx'),providers=['CPUExecutionProvider'])
    data=s.run(None,{s.get_inputs()[0].name:np.tile(canvas.astype('f')/255,(1,3,1,1))})[0][0]
    boxes=[[],[]]
    for l,t,r,b,score,c in data:
        if score<.48: continue
        l,t,r,b=np.round((np.array([l,t,r,b])-[x,y,x,y])/scale).astype(int).tolist()
        l,t,r,b=max(l,0),max(t,0),min(r,w),min(b,h)
        if r>l and b>t: boxes[int(c)].append((l,t,r,b))
    return boxes

