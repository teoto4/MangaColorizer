"""Reproduce the exact, optional local role-conditioning bundle without discovery."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))
from mip import role_assets as assets
from mip.runtime import local


def restore(root, directory=None):
    spec = assets.specification(root)
    folder = local(root,assets.FOLDER)
    todo = []
    for key,row in spec['files'].items():
        dest = local(folder,Path(key))
        if dest.exists():
            assets.check_file(dest,row)
        else:
            todo.append((key,row,dest))
    if shutil.disk_usage(root).free < sum(row['bytes'] for _,row,_ in todo)+100*1024**2:
        raise RuntimeError('Недостаточно места для Role Ref.')
    for key,row,dest in todo:
        dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
            path = Path(temp)/dest.name
            if directory is not None:
                shutil.copyfile(local(directory.resolve(),Path(key)),path)
            else:
                url = 'https://huggingface.co/{source}/resolve/{revision}/'.format(**spec)+key
                subprocess.run(['curl.exe','--retry','4','--proto','=https','--proto-redir','=https',
                                '--max-filesize',str(row['bytes']),'-fLsS','-o',str(path),url],check=True)
            assets.check_file(path,row)
            if dest.exists():
                raise FileExistsError(dest)
            path.rename(dest)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--verify-only',action='store_true')
    group.add_argument('--from-directory',type=Path)
    args = parser.parse_args()
    if not args.verify_only:
        restore(ROOT,args.from_directory)
    assets.verify(ROOT)
    print('Role Ref KV 3.1 · runtime 3.2.3 · verified',len(assets.FILES),'files')
