"""One local Native run from a named monochrome scan. Paths relative to Logs."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'engine'))

from mip.runtime import local, local_gpu_job
from mip import moss_native


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('scan',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--hot',type=int,default=12)
    cli.add_argument('--full',action='store_true',help='Use the larger unscaled grid with a smaller resident cache')
    opts = cli.parse_args()
    src = local(ROOT/'Logs',opts.scan)
    dest = local(ROOT/'Logs',opts.output)
    with local_gpu_job(ROOT):
        dest.mkdir(exist_ok=False,parents=True)
        moss_native.render(ROOT,src,dest,opts.hot,full=opts.full)
