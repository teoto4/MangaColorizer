"""Acquire one colour layer per donor for an explicitly selected local sequence."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'engine'),str(ROOT/'tools')]
from colour_trial import read,save,checked,check,entry
from mip.runtime import digest,local,local_gpu_job
from mip import moss_native,moss_direct_job
import paint


def plan(folder,files):
    check(files and len(files)==len(set(files)), 'Specify unique files relative to input')
    inputs = []
    for name in files:
        src = local(ROOT/'input',name)
        source = entry(src)
        check(not moss_direct_job.existing_colour(src),'Skip already coloured originals')
        gray = paint.read(src)
        size = gray.shape[::-1]
        padded = moss_native.geometry(*size)
        check(digest(src)==source['sha256'])
        inputs.append((source,size,padded))
    check(len({x[0]['sha256'] for x in inputs})==len(inputs),'Duplicate source')
    folder.mkdir(parents=True,exist_ok=False)
    rows = []
    for n,(source,size,padded) in enumerate(inputs,1):
        path = checked(source)
        workspace = folder/str(n)
        workspace.mkdir()
        target = workspace/'scan.png'
        gray = paint.read(path)
        with target.open('xb') as f:
            Image.fromarray(gray).save(f,format='PNG')
        rows.append(dict(name=path.stem,folder=str(n),source=source,scan=entry(target),
                         size=list(size),grid=list(padded)))
    save(folder/'selection.json',rows)
    return rows


def flux_signature():
    weights = {}
    manifest = read(ROOT/'artifacts.json')
    for key in ('flux-2-klein-4b-Q8_0.gguf','Qwen3-4B-Q8_0.gguf','flux2-vae.safetensors'):
        sha = next(row['sha256'] for row in manifest if row['name']==key)
        check(digest(ROOT/'models'/key)==sha,'Unexpected FLUX weights')
        weights[key] = sha
    return dict(model='flux-2-klein-4b-Q8_0',seed=42,side=1152,sampler='euler',steps=4,
                cfg=1,weights=weights,tool=digest(ROOT/'engine/flux/sd-cli.exe'),
                code=digest(Path(paint.__file__)),palette='')


def acquire_flux(path,scan,signature):
    path.mkdir()
    t = time.perf_counter()
    with local_gpu_job(ROOT):
        with Image.open(checked(scan)) as im:
            gray = np.array(im.convert('L'))
        image = paint.flux(gray,path,seed=signature['seed'],side=signature['side'])
    check(image.shape[1::-1]==paint.size(gray,signature['side']) and image.std()>4)
    check(checked(scan).exists())
    save(path/'flux.json',entry(path/'paint.png',scan=scan['sha256'],params=signature,
                               elapsed=round(time.perf_counter()-t,3)))


def acquire_native(path,scan):
    src = checked(scan).relative_to(ROOT/'Logs')
    dest = path.relative_to(ROOT/'Logs')
    cmd = [ROOT/'engine/studio_runtime/py/python.exe','-B','-u','-X','utf8',
           ROOT/'tools/probe_moss_native.py',src,dest]
    with (path.parent/'native.log').open('ab') as log:
        subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1200)


def receipt(row,path,mode):
    if mode=='flux':
        layer = read(path/'flux.json')
        check(checked(layer)==path/'paint.png' and layer['scan']==row['scan']['sha256'])
        return layer
    proof = read(path/'native.json')
    check(proof['source']==row['scan']['sha256'] and proof['size']==row['size'] and
          proof['padded']==row['grid'] and proof['version']==moss_native.VERSION)
    layer = entry(path/'raw.png',elapsed=proof['elapsed'],scan=proof['source'],
                  proof=digest(path/'native.json'))
    check(proof['sha256']==layer['sha256'])
    return layer


def generate(folder,mode):
    rows = read(folder/'selection.json')
    signature = None
    for row in rows:
        checked(row['source'])
        scan = checked(row['scan'])
        path = local(folder,Path(row['folder']))/mode
        check(scan==path.parent/'scan.png')
        print(mode,row['name'],time.strftime('%H:%M:%S'),flush=True)
        if (path/(mode+'.json')).is_file():
            receipt(row,path,mode)
            print('reused',flush=True)
            continue
        check(not path.exists(),'Incomplete layer. Inspect the log before any further run.')
        if mode=='native':
            acquire_native(path,row['scan'])
        else:
            if signature is None:
                signature = flux_signature()
            acquire_flux(path,row['scan'],signature)
        layer = receipt(row,path,mode)
        print('verified',layer['elapsed'],flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('action',choices=['prepare','flux','native','both'])
    cli.add_argument('files',type=Path,nargs='*')
    args = cli.parse_args()
    folder = local(ROOT/'Logs',args.folder)
    if args.action=='prepare':
        plan(folder,args.files)
    else:
        if args.files:
            cli.error('Use the selection recorded by prepare')
        for mode in (('flux','native') if args.action=='both' else (args.action,)):
            generate(folder,mode)
