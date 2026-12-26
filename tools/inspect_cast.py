"""Create an offline draft cast for a single source folder."""
import argparse
from datetime import datetime
import sys
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

import batch
from mip import cast_index
from mip.runtime import local, local_gpu_job


def select(root,folder,names):
    base = local(root/'input',Path(folder))
    entries = [p for p in batch.inputs(base,webp=True) if p.parent==base]
    if names:
        wanted = set(names)
        entries = [p for p in entries if p.name in wanted]
        if len(entries)!=len(wanted):
            raise ValueError('Некоторые страницы недоступны.')
    return cast_index.validate_files(root,entries)[0]


def report(at,total,title):
    print(f'[{at}/{total}] {title}',flush=True)


def main():
    parser = argparse.ArgumentParser(description='Отдельные предположения о сходстве портретов одной главы')
    parser.add_argument('folder',help='Название подпапки под input')
    parser.add_argument('--pages',nargs='+',help='Имена файлов внутри папки')
    parser.add_argument('--recheck',action='store_true',help='Повторная сверка похожих групп через локальную Qwen3.5')
    args = parser.parse_args()
    entries = select(ROOT,args.folder,args.pages)
    folder = ROOT/'Result'/'Cast'/(datetime.now().strftime('%Y%m%d-%H%M%S-')+uuid4().hex[:8])
    with local_gpu_job(ROOT):
        out = cast_index.build(ROOT,entries,folder,progress=report,recheck=args.recheck)
    print(f"Портретов {len(out['portraits'])}. Групп сходства {len(out['groups'])}.")
    print(folder/'index.html')


if __name__=='__main__':
    main()
