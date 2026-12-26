"""Cooperative stop. Each run has its own signal and retains the original drafts."""
from pathlib import Path
import json
import re
import hashlib
import shutil
import os

ROOT=Path(__file__).resolve().parents[1]

def still_webp(path):
    """The interactive picker can opt in. Never silently take frame zero."""
    from PIL import Image
    try:
        with Image.open(path,formats=['WEBP']) as item:
            return item.n_frames==1
    except (OSError,ValueError,KeyError,Image.DecompressionBombError):
        return False


def inputs(folder,recursive=False,*,webp=False):
    key=lambda p:re.sub(r'\d+',lambda m:m[0].zfill(12),str(p).lower())
    def images(stream):
        allowed={'.jpg','.jpeg','.png'}
        if webp:
            allowed.add('.webp')
        root=folder.resolve()
        return sorted((p for p in stream if p.suffix.lower() in allowed
                       and p.relative_to(folder).parts[0].casefold()!='study'
                       and p.is_file() and p.resolve().is_relative_to(root)
                       and (p.suffix.lower()!='.webp' or still_webp(p))),key=key)
    direct=images(folder.iterdir())
    if direct and not recursive:return direct
    return images(folder.rglob('*'))

class Stop:
    def __init__(self,log):
        self.log=log
        self.signal=log/'stop.request'
        self.active=log/'active'
    def __enter__(self):
        self.active.write_text(str(os.getpid()))
        return self
    def __exit__(self,*_):
        self.active.unlink(missing_ok=True)
    def __call__(self):
        return self.signal.exists()

def request(logs):
    count=0
    for active in logs.glob('20*-*/active'):
        (active.parent/'stop.request').touch()
        count+=1
    return count

def export(entries):
    """No GPU calls or source reads here. Only complete and verified drafts."""
    failed=0
    for record,job,dest in entries:
        if (record/'run.json').exists():continue
        try:
            src=Path(job['draft'])
            sha=hashlib.sha256(src.read_bytes()).hexdigest()
            if sha!=job['draft_hash']:raise ValueError('Draft changed')
            dest.mkdir(parents=True,exist_ok=True)
            tmp=record/'stopped.partial'
            shutil.copyfile(src,tmp)
            if hashlib.sha256(tmp.read_bytes()).hexdigest()!=sha:raise ValueError('Copy failed')
            stem=Path(job['source']).stem
            for n in range(1,100000):
                out=dest/(stem+('' if n==1 else f' ({n})')+'.png')
                if out.exists():continue
                try:
                    tmp.rename(out)
                    break
                except FileExistsError:continue
            else:raise FileExistsError(stem)
            job.update(output=str(out.resolve()),output_hash=sha,review_skipped='stop')
            (record/'run.json').write_text(json.dumps(job,ensure_ascii=False,indent=2),encoding='utf8')
            print('Сохранено без общей сверки',out.name,flush=True)
        except Exception as exc:
            failed+=1
            print('Ошибка сохранения',record,exc,flush=True)
    return failed

if __name__=='__main__':
    count=request(ROOT/'Logs')
    print('Запрошена остановка. Дождитесь сообщения о сохранении в окне раскраски.'
          if count else 'Нет активной раскраски.')
