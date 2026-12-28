"""Frozen monochrome features for a new print-only study. No evaluation colours are opened."""
from pathlib import Path
import argparse
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'engine'),str(ROOT/'tools')]
import moss_cloth_maps as maps
from moss_cloth_maps import read,save as write
from mip.runtime import digest,local,local_gpu_job
from mip.moss_author import require


def entry(path):
    return dict(file=path.relative_to(ROOT).as_posix(),sha256=digest(path))


def checked(source,folder):
    path=local(folder,ROOT/source['file'])
    require(entry(path)==source,'Changed pair for material probe')
    return path


@maps.torch.inference_mode()
def extract(job,profile,split):
    study=read(job/'set.json')
    require(study['schema']=='moss-print-pairs-1','Unexpected print study')
    materials=maps.load_head(profile)
    model=maps.dino_model()
    maps.torch.set_num_threads(4)
    slot=local(job,Path('prints-'+split))
    slot.mkdir(exist_ok=True)
    spec=dict(data=digest(job/'set.json'),profile=entry(profile/'profile.json'),
              engine=digest(Path(maps.__file__)),worker=digest(Path(__file__)))
    for index,row in enumerate(study['pairs']):
        if row['group']!=split:
            continue
        if split!='train':
            require(row['mode']=='gray','Only plain monochrome inputs allowed')
        source=row['target'] if split=='train' else row['scan']
        path=checked(source,job/'pairs')
        note=dict(spec=spec,index=index,source=source,mode=split)
        out=slot/f'{index}.npz'
        seal=out.with_suffix('.json')
        if seal.is_file():
            require(read(seal)==dict(note,output=entry(out)),'Changed drawing field')
            continue
        with maps.Image.open(path)as im:
            require(list(im.size)==study['shape'] and (split=='train' or im.mode=='L'),'Changed geometry')
            values=maps.field(model,im.convert('L'),materials)
        with out.open('xb')as handle:
            maps.np.savez(handle,**values)
        write(seal,dict(note,output=entry(out)))
    print('Verified',split,len(list(slot.glob('*.json'))),'monochrome fields')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('material',type=Path)
    cli.add_argument('splits',nargs='+',choices=['train','validation','test'])
    args=cli.parse_args()
    with local_gpu_job(ROOT):
        for split in args.splits:
            extract(local(ROOT/'Logs',args.job),local(ROOT/'models',args.material),split)
