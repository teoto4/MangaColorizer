"""Verify the optional drawing recognisers, or explicitly fetch missing pinned ONNX files."""
import argparse
from pathlib import Path
import sys
import urllib.request
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
from mip import ink_parts as masks,ink_protect as guard,ink_locator as loc
from mip.cloth_book import child,ensure
from mip.runtime import digest,local,Registry


def catalogue(benchmark=False):
    for k in ('medium','xl') if benchmark else ('medium',):
        item=masks.WEIGHTS[k]
        yield masks.REPOSITORY,masks.REVISION,item[0],item
    for net in (loc,guard):
        yield net.REPOSITORY,net.REVISION,net.ARTIFACT,net.WEIGHT


def verify(file,item):
    return file.is_file() and file.stat().st_size==item[1] and digest(file)==item[2]


def restore(home,repo,rev,remote,item):
    url='https://huggingface.co/'+repo+'/resolve/'+rev+'/'+remote
    temp=child(home,'.partial-'+uuid4().hex)
    target=child(home,item[0])
    ensure(not target.exists(),'Файл существует. Перезапись отключена.')
    with urllib.request.urlopen(url,timeout=90) as reader:
        ensure(reader.geturl().startswith('https://'),'Требуется HTTPS.')
        n=0
        with temp.open('xb') as f:
            while chunk:=reader.read(1024*1024):
                n+=len(chunk)
                ensure(n<=item[1],'Файл больше ожидаемого размера.')
                f.write(chunk)
    ensure(verify(temp,item),'Файл не прошёл проверку размера и SHA-256.')
    ensure(not target.exists(),'Файл уже существует.')
    temp.rename(target)


def run(fetch=False,benchmark=False):
    home=local(ROOT,Path('models')/'illustrated-regions')
    if fetch:
        home.mkdir(exist_ok=True,parents=True)
    missing=[]
    for repo,rev,remote,item in catalogue(benchmark):
        path=child(home,item[0])
        if not path.exists() and fetch:
            print('Загрузка',repo,rev,remote,flush=True)
            restore(home,repo,rev,remote,item)
        ok=verify(path,item)
        print(item[0],item[1],'OK' if ok else 'Проверьте файл')
        if not ok:
            missing.append(path.name)
    ensure(not missing,'Отсутствуют или изменены файлы из перечня.')
    model=Registry(ROOT).resolve('mask')
    model.verify()
    print(model.name,'OK')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--fetch',action='store_true',help='Загрузить только отсутствующие файлы со сверкой SHA-256')
    cli.add_argument('--benchmark',action='store_true',help='Включить также XL для сравнения')
    args=cli.parse_args()
    run(args.fetch,args.benchmark)
