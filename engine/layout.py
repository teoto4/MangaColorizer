import numpy as np, cv2, onnxruntime as rt
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def detections(g, session):
    h,w=g.shape
    scale=1024/max(w,h)
    a=cv2.resize(g,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
    y,x=[(1024-v)//2 for v in a.shape]
    canvas=np.full((1024,1024),114,np.uint8)
    canvas[y:y+a.shape[0],x:x+a.shape[1]]=a
    data=session.run(None,{session.get_inputs()[0].name:np.tile(canvas.astype('f')/255,(1,3,1,1))})[0][0]
    for l,t,r,b,score,c in data:
        l,t,r,b=np.round((np.array([l,t,r,b])-[x,y,x,y])/scale).astype(int).tolist()
        l,t,r,b=max(l,0),max(t,0),min(r,w),min(b,h)
        if r>l and b>t and int(c) in (0,1):
            yield (l,t,r,b), float(score), int(c)

def new_session():
    return rt.InferenceSession(str(ROOT/'models/panels.onnx'),providers=['CPUExecutionProvider'])

def layout(g, *, session=None):
    boxes=[[],[]]
    for rect,score,kind in detections(g,session if session is not None else new_session()):
        if score>=.48:boxes[kind].append(rect)
    return boxes

