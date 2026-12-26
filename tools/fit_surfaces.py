"""Fit, inspect, export or restore an optional local material profile."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

from mip import surface_learning as sl, surface_maps as sm
from mip.runtime import digest, local, local_gpu_job


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--evidence',type=Path,help='Local JSON manifest under Logs')
    mode.add_argument('--restore',type=Path,help='Portable .mksurface file')
    mode.add_argument('--revision',help='Installed SHA-256 or "active"')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--activate',action='store_true',help='Set the optional local pointer')
    parser.add_argument('--backup',action='store_true',help='Write an immutable copy to Result/Recovery')
    return parser.parse_args()


def run(root, args):
    encoders = sl.model_files(root)
    if args.evidence:
        path = local(root/'Logs',args.evidence.absolute())
        if path.stat().st_size > 2**20:
            raise ValueError('Слишком большой список отметок')
        samples = json.loads(path.read_text('utf-8-sig'))['samples']
        job = root/'Logs/surfaces'/(datetime.now().strftime('%Y%m%d-%H%M%S-')+uuid.uuid4().hex[:8])
        print('Журнал',job,flush=True)
        proof = sm.execute(root,job,samples,training=True,device=args.device)
        if proof['encoders'] != encoders:
            raise ValueError('Во время обучения изменились веса')
        blob = (job/'profile.mksurface').read_bytes()
    elif args.restore:
        path = args.restore
        if path.drive.startswith('\\\\') or path.suffix.lower() != '.mksurface' or path.stat().st_size > 256*1024:
            raise ValueError('Нужен локальный файл .mksurface')
        blob = path.read_bytes()
    else:
        version = sl.active(root) if args.revision=='active' else args.revision
        if not version:
            raise ValueError('Пока нет активного профиля')
        sl.read_version(root,version,encoders)
        blob = sl.version_path(root,version).read_bytes()
    revision = sl.install(root,blob,encoders,activate=args.activate)
    _, info = sl.read_version(root,revision,encoders)
    print('Профиль',revision)
    print('Отметки',info['labels'],'Активен',sl.active(root)==revision)
    if args.backup:
        path = local(root,Path('Result/Recovery/Surfaces')/(revision+'.mksurface'))
        path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            with path.open('xb') as f:
                f.write(blob)
        if digest(path) != revision:
            raise ValueError('Файл резервной копии отличается. Существующий файл сохранён.')
        print('Резервная копия',path)
    return revision


if __name__ == '__main__':
    args = arguments()
    with local_gpu_job(ROOT):
        run(ROOT,args)
