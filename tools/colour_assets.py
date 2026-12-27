"""Fetch only the opt-in benchmark assets named in Config/colour-candidates.json."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import quote
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT/'models'/'colour-candidates'
SOURCE = ROOT/'Config'/'colour-candidates.json'


def verify(file, row):
    if file.stat().st_size != row['size']:
        raise ValueError(f'Unexpected file size for {file}')
    with file.open('rb') as binary:
        if hashlib.file_digest(binary,'sha256').hexdigest() != row['sha256']:
            raise ValueError(f'Unexpected hash for {file}')
    return file


def asset(name, download=False):
    row = json.loads(SOURCE.read_bytes())[name]
    legacy = ROOT/'Logs/context-21/weights/manga-colorizer-int8.onnx'
    if name=='manga-colorization/manga-colorizer-int8.onnx' and legacy.is_file():
        return verify(legacy,row)
    target = (CACHE/name).resolve()
    if not target.is_relative_to(CACHE.resolve()):
        raise ValueError(name)
    if target.exists() or not download:
        return verify(target,row)
    target.parent.mkdir(parents=True,exist_ok=True)
    part = target.with_suffix('.'+uuid4().hex+'.part')
    url = 'https://huggingface.co/'+row['repo']+'/resolve/'+row['rev']+'/'+quote(row['name'])
    print('Fetching',name,row['size'],flush=True)
    with urlopen(url,timeout=90) as stream,part.open('xb') as f:
        while chunk := stream.read(1024*1024):
            if f.tell()+len(chunk)>row['size']:
                raise ValueError('Oversized file')
            f.write(chunk)
    verify(part,row)
    part.rename(target)
    return target


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--download',action='store_true')
    args = cli.parse_args()
    for item in sorted(json.loads(SOURCE.read_bytes())):
        print(asset(item,args.download),flush=True)
