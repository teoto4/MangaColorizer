"""Isolated optional Studio pass for a local book. No MOSS, WAN or colour generation."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import moss_material_observe as engine


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('profile',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('indices',nargs='+',type=int)
    args=cli.parse_args()
    base=engine.local(engine.ROOT/'Logs',args.job)
    profile=engine.local(engine.ROOT/'models/moss-author',args.profile)
    with engine.local_gpu_job(engine.ROOT):
        engine.observe(base,profile,base/'fields',engine.local(base,args.output),args.indices)
