"""Write a local-only, portable review from already selected, verified illustration PNGs."""
import json
from pathlib import Path
import re
import sys
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engine'))
from mip.runtime import digest,local


def validate(ok):
    if not ok:
        raise ValueError('Проверьте изображения и структуру галереи.')


def write(folder,doc,evidence):
    """No server, remote resources, cloud assets or API keys. Only relative PNG links."""
    folder = folder.resolve(strict=True)
    view = folder/'Compare.html'
    proof = folder/'Evidence.json'
    validate(not view.exists() and not proof.exists())
    text = lambda s:isinstance(s,str) and s.strip()
    validate(all(text(doc[k]) for k in ('title','lead','mark')) and doc['sections'])
    link,label = doc['other']
    validate(link in ('Adult/Compare.html','../Compare.html','#') and text(label))
    images = {}
    for part in doc['sections']:
        validate(all(text(part[k]) for k in ('short','title','note','label')))
        validate(part['items'] and part['view'] in ('detail','wide','plain') and
                 type(part['cols']) is int and 1<=part['cols']<=4)
        for item in part['items']:
            key = item['src']
            validate(re.fullmatch(r'(?:[a-zA-Z0-9_-]+/)?[a-zA-Z0-9_-]+\.png',key)
                     and text(item['name']) and text(item['caption']))
            path = local(folder,Path(key))
            if key not in images:
                with Image.open(path) as im:
                    validate(im.format=='PNG' and im.n_frames==1)
                    im.verify()
                    size = im.size
                images[key] = dict(sha256=digest(path),size=size)
    template = Path(__file__).with_suffix('.html').read_text('utf8')
    validate(template.count('{{SHOWCASE}}')==1)
    data = json.dumps(doc,ensure_ascii=False,allow_nan=False).replace('<',r'\u003c')
    audit = dict(evidence,images=images,status='hypothesis',template=digest(Path(__file__).with_suffix('.html')))
    payload = json.dumps(audit,ensure_ascii=False,indent=2,allow_nan=False)
    with proof.open('x',encoding='utf8') as f:
        f.write(payload)
    with view.open('x',encoding='utf8') as f:
        f.write(template.replace('{{SHOWCASE}}',data))
    return view
