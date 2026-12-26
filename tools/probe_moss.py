"""Independent, local MOSS colour probe. Requires the Studio Python and Comfy installation."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

from mip.runtime import digest,local,local_gpu_job
from moss_worker import generate


def parse():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output',type=Path,help='New directory under the project Logs folder')
    cli.add_argument('pages',type=Path,nargs='+')
    opts = cli.parse_args()
    names = {p.stem.casefold() for p in opts.pages}
    if len(names)!=len(opts.pages) or not all(p.is_file() for p in opts.pages):
        cli.error('Choose existing pages with distinct file stems')
    opts.output = local(ROOT/'Logs',opts.output.resolve().relative_to((ROOT/'Logs').resolve()))
    return opts


def files():
    specs = json.loads((ROOT/'Config/moss-probe.json').read_text('utf-8-sig'))
    result = {}
    for key,spec in specs.items():
        path = local(ROOT/'models/moss-probe',Path(spec['name']))
        if path.stat().st_size!=spec['bytes'] or digest(path)!=spec['sha256']:
            raise ValueError(f'Check {path.name} with Restore-Context.ps1 -VerifyOnly -MossProbe')
        result[key] = str(path)
    return result


if __name__=='__main__':
    args = parse()
    with local_gpu_job(ROOT):
        from studio_anima import torch
        resources = files()
        args.output.mkdir(parents=True)
        with torch.inference_mode():
            generate(args,resources)
