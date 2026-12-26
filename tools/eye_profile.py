"""Verify, export or restore an optional local eye profile. No images or network."""
from pathlib import Path
import argparse
import hashlib
import os
import sys

if __name__=='__main__':
    os.environ['OPENBLAS_NUM_THREADS'] = '2'

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

from mip import iris_projection as ip
from mip.runtime import local


def archive(root,revision):
    return local(root,Path('Result/Recovery/Eyes')/(ip.signature(revision)+'.mkiris'))


def checked(blob,revision,encoders):
    if hashlib.sha256(blob).hexdigest()!=revision:
        raise ValueError('Не совпала версия архива глаз')
    return ip.deserialize(blob,encoders)[1]


def recover(root,revision,encoders,activate=False):
    p = archive(root,revision)
    if p.stat().st_size>ip.SHAPE+12+ip.META_LIMIT:
        raise ValueError('Слишком большой файл')
    blob = p.read_bytes()
    checked(blob,revision,encoders)
    return ip.install(root,blob,encoders,activate=activate)


def backup(root,revision,encoders):
    ip.read_version(root,revision,encoders)
    blob = ip.version_path(root,revision).read_bytes()
    checked(blob,revision,encoders)
    target = archive(root,revision)
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():
        with target.open('xb') as f:
            f.write(blob)
    if target.stat().st_size!=len(blob) or target.read_bytes()!=blob:
        raise ValueError('Имеющийся архив отличается. Он не был изменён.')
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('revision',nargs='?',help='SHA256 of a local .mkiris file')
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument('--backup',action='store_true',help='Export to Result/Recovery/Eyes')
    operation.add_argument('--restore',action='store_true',help='Import from Result/Recovery/Eyes')
    operation.add_argument('--refit',action='store_true',help='Rebuild this exact profile from local normal equations')
    parser.add_argument('--activate',action='store_true',help='Select this validated version locally')
    args = parser.parse_args()
    revision = args.revision or ip.active(ROOT)
    if not revision:
        parser.error('Укажите версию профиля. Активный профиль не выбран.')
    encoders = ip.sl.model_files(ROOT)
    if args.restore:
        recover(ROOT,revision,encoders,args.activate)
    elif args.refit:
        from mip import iris_rebuild
        blob = iris_rebuild.recover(ROOT,revision,encoders)
        ip.install(ROOT,blob,encoders,activate=args.activate)
        print('Все 13 проекций пересчитаны, контрольная сумма совпала')
    _,info = ip.read_version(ROOT,revision,encoders)
    if args.backup:
        print(backup(ROOT,revision,encoders))
    if args.activate and not (args.restore or args.refit):
        blob = ip.version_path(ROOT,revision).read_bytes()
        checked(blob,revision,encoders)
        ip.install(ROOT,blob,encoders,activate=True)
    print('Профиль проверен',revision,'активен',ip.active(ROOT)==revision)
    print('Набор обучения',info['corpus'])


if __name__=='__main__':
    main()
